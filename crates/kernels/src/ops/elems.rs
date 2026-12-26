//! 逐元素 / 视图 / 采样 / 铸边界 生产算子元数据。

use crate::contract::{Dtype, Law};
use crate::spec::{
    meta_of, pools, CaptureEvidence, Determinism, KernelMeta, KernelSpec, LayoutTag, Param,
    PoolAccess,
};
use owl_macros::kernel_tags;

/// `owl_narrow_strided_f16` —— 窄切物化(逐 token 视图;`outer/src_dim/start/out_dim` 四标量)
pub struct NarrowStridedF16;

#[kernel_tags("dom.elem", "role.elem")]
impl KernelSpec for NarrowStridedF16 {
    const ENTRY: &'static str = "owl_narrow_strided_f16";
    const SRC: &'static str = "cu/elems/narrow_strided.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("src", Dtype::F16, 2),
        Param::sz("outer"),
        Param::sz("src_dim"),
        Param::sz("start"),
        Param::sz("out_dim"),
        Param::t_out("dst", Dtype::F16, 2),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

/// `owl_gemv_dual_f16` —— 双权 GEMV(b/a 投影单发)
pub struct GemvDualF16;

#[kernel_tags("dom.elem", "role.gemv", "phase.decode")]
impl KernelSpec for GemvDualF16 {
    const ENTRY: &'static str = "owl_gemv_dual_f16";
    const SRC: &'static str = "cu/elems/gemv_dual_f16.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("wb", Dtype::F16, 2),
        Param::t_in("wa", Dtype::F16, 2),
        Param::t_in("x", Dtype::F16, 2),
        Param::i32("rows_b"),
        Param::i32("rows_a"),
        Param::i32("cols"),
        Param::t_out("y", Dtype::F16, 2),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

/// `owl_gemv_i8w_f16` —— **int8 权重 × f16 激活的 GEMV**(m=1 decode;P1.5-a)
///
/// 语义见 `.cu` 头注:`y[token,r] = scale[r] · Σ_k w_i8[r,k] · x[token,k]`;
/// per-row 对称量化(装载期现算),`cols % 16 == 0`(几何侧断言)。
pub struct GemvI8wF16;

#[kernel_tags("dom.elem", "role.gemv", "quant.int8", "feat.head", "phase.decode")]
impl KernelSpec for GemvI8wF16 {
    const ENTRY: &'static str = "owl_gemv_i8w_f16";
    const SRC: &'static str = "cu/elems/gemv_i8w_f16.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("w", Dtype::I8, 2),
        Param::t_in("scale", Dtype::F32, 1),
        Param::t_in("x", Dtype::F16, 2),
        Param::i32("rows"),
        Param::i32("cols"),
        Param::t_out("y", Dtype::F16, 2),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

/// `owl_add_f16` —— 逐元素加(宏实例化;fc 部分和累加)
pub struct AddF16;

#[kernel_tags("dom.elem", "role.elem")]
impl KernelSpec for AddF16 {
    const ENTRY: &'static str = "owl_add_f16";
    const SRC: &'static str = "cu/elems/add.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("a", Dtype::F16, 0),
        Param::t_in("b", Dtype::F16, 0),
        Param::t_out("out", Dtype::F16, 0),
        Param::sz("n"),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

/// `owl_add_bf16` —— 同上(BF16 域;草稿 fc 累加)
pub struct AddBf16;

#[kernel_tags("dom.elem", "role.elem")]
impl KernelSpec for AddBf16 {
    const ENTRY: &'static str = "owl_add_bf16";
    const SRC: &'static str = "cu/elems/add.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("a", Dtype::BF16, 0),
        Param::t_in("b", Dtype::BF16, 0),
        Param::t_out("out", Dtype::BF16, 0),
        Param::sz("n"),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

/// `owl_sigmoid_f16` —— 逐元素 sigmoid
pub struct SigmoidF16;

#[kernel_tags("dom.elem", "role.elem")]
impl KernelSpec for SigmoidF16 {
    const ENTRY: &'static str = "owl_sigmoid_f16";
    const SRC: &'static str = "cu/elems/sigmoid.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("x", Dtype::F16, 0),
        Param::t_out("out", Dtype::F16, 0),
        Param::sz("n"),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

/// `owl_sigmoid_gate_mul_f16` —— attention 门融合(gate 先 sigmoid 再乘 x)
pub struct SigmoidGateMulF16;

#[kernel_tags("dom.elem", "role.elem")]
impl KernelSpec for SigmoidGateMulF16 {
    const ENTRY: &'static str = "owl_sigmoid_gate_mul_f16";
    const SRC: &'static str = "cu/elems/sigmoid_gate_mul_f16.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("gate", Dtype::F16, 0),
        Param::t_in("x", Dtype::F16, 0),
        Param::sz("n"),
        Param::t_out("out", Dtype::F16, 0),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

/// `owl_cast_f16_bf16` —— 铸边界(f16 → bf16;入草稿)
pub struct CastF16Bf16;

#[kernel_tags("dom.elem", "role.elem")]
impl KernelSpec for CastF16Bf16 {
    const ENTRY: &'static str = "owl_cast_f16_bf16";
    const SRC: &'static str = "cu/elems/cast.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("x", Dtype::F16, 0),
        Param::i32("n"),
        Param::t_out("out", Dtype::BF16, 0),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

/// `owl_cast_bf16_f16` —— 铸边界(bf16 → f16;出草稿)
pub struct CastBf16F16;

#[kernel_tags("dom.elem", "role.elem")]
impl KernelSpec for CastBf16F16 {
    const ENTRY: &'static str = "owl_cast_bf16_f16";
    const SRC: &'static str = "cu/elems/cast.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("x", Dtype::BF16, 0),
        Param::i32("n"),
        Param::t_out("out", Dtype::F16, 0),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

/// **首轮拼接的输入槽数**(`owl_concat_rows_{f16,f32}` = `i0..i{15}`;arity 固定)。
///
/// 16 = **核声明面的事实**(两张表都恰好 16 槽)—— DFlash2 K=1..15
/// 单 block 的 verify 行数 = K+1 最大 16。调用方(engine 的“固定槽树”
/// 把 t 行 pad 到 16 槽)与装配期门**都取本常量**,不许各写一个字面量;
/// 改核时本处跟着改,`concat_rows_slots_lock` 拿两张表逐槽核。
pub const CONCAT_ROWS_SLOTS: usize = 16;

/// `owl_concat_rows_f16` —— 16 路行拼接(arity 16 = 固定)
pub struct ConcatRowsF16;

#[kernel_tags("dom.elem", "role.elem")]
impl KernelSpec for ConcatRowsF16 {
    const ENTRY: &'static str = "owl_concat_rows_f16";
    const SRC: &'static str = "cu/elems/concat.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("i0", Dtype::F16, 0),
        Param::t_in("i1", Dtype::F16, 0),
        Param::t_in("i2", Dtype::F16, 0),
        Param::t_in("i3", Dtype::F16, 0),
        Param::t_in("i4", Dtype::F16, 0),
        Param::t_in("i5", Dtype::F16, 0),
        Param::t_in("i6", Dtype::F16, 0),
        Param::t_in("i7", Dtype::F16, 0),
        Param::t_in("i8", Dtype::F16, 0),
        Param::t_in("i9", Dtype::F16, 0),
        Param::t_in("i10", Dtype::F16, 0),
        Param::t_in("i11", Dtype::F16, 0),
        Param::t_in("i12", Dtype::F16, 0),
        Param::t_in("i13", Dtype::F16, 0),
        Param::t_in("i14", Dtype::F16, 0),
        Param::t_in("i15", Dtype::F16, 0),
        Param::sz("n"),
        Param::sz("r"),
        Param::sz("d"),
        Param::t_out("out", Dtype::F16, 2),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

/// `owl_concat_cols_f16` —— **列栈**：n 份 `[T,d]` → `[T, n·d]`。
///
/// Qwen4 的 HC 是 4 条 `[T,H]` 残差流，而 PLE 的 gate/conv 吃整块
/// `[T, C]`（C = hc·H）⇒ 注入前先列栈、注入后按列窄切回 4 条。
/// 槽序与行栈同律（16 输入槽，n < 16 时多余槽不读）。
pub struct ConcatColsF16;

#[kernel_tags("dom.elem", "role.elem")]
impl KernelSpec for ConcatColsF16 {
    const ENTRY: &'static str = "owl_concat_cols_f16";
    const SRC: &'static str = "cu/elems/concat.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("i0", Dtype::F16, 0),
        Param::t_in("i1", Dtype::F16, 0),
        Param::t_in("i2", Dtype::F16, 0),
        Param::t_in("i3", Dtype::F16, 0),
        Param::t_in("i4", Dtype::F16, 0),
        Param::t_in("i5", Dtype::F16, 0),
        Param::t_in("i6", Dtype::F16, 0),
        Param::t_in("i7", Dtype::F16, 0),
        Param::t_in("i8", Dtype::F16, 0),
        Param::t_in("i9", Dtype::F16, 0),
        Param::t_in("i10", Dtype::F16, 0),
        Param::t_in("i11", Dtype::F16, 0),
        Param::t_in("i12", Dtype::F16, 0),
        Param::t_in("i13", Dtype::F16, 0),
        Param::t_in("i14", Dtype::F16, 0),
        Param::t_in("i15", Dtype::F16, 0),
        Param::sz("n"),
        Param::sz("r"),
        Param::sz("d"),
        Param::t_out("out", Dtype::F16, 2),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static CONCAT_COLS_F16: KernelMeta = meta_of::<ConcatColsF16>();

/// `owl_concat_cols_v8_f16` —— 同语义的 **16 B 向量**档（`d % 8 == 0`）。
///
/// 2026-12-05 nsys 定谳：单元素档在 T=1024/n=4/d=2048 的 16.8 MB 列栈上
/// 1.77 ms（19 GB/s，32768 个小 block 调度绑死），占 Qwen4 prefill GPU 时间
/// 11.7%。本档 = 每线程一个 `uint4`，语义/槽序与单元素档逐字相同。
pub struct ConcatColsV8F16;

#[kernel_tags("dom.elem", "role.elem")]
impl KernelSpec for ConcatColsV8F16 {
    const ENTRY: &'static str = "owl_concat_cols_v8_f16";
    const SRC: &'static str = "cu/elems/concat.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("i0", Dtype::F16, 0),
        Param::t_in("i1", Dtype::F16, 0),
        Param::t_in("i2", Dtype::F16, 0),
        Param::t_in("i3", Dtype::F16, 0),
        Param::t_in("i4", Dtype::F16, 0),
        Param::t_in("i5", Dtype::F16, 0),
        Param::t_in("i6", Dtype::F16, 0),
        Param::t_in("i7", Dtype::F16, 0),
        Param::t_in("i8", Dtype::F16, 0),
        Param::t_in("i9", Dtype::F16, 0),
        Param::t_in("i10", Dtype::F16, 0),
        Param::t_in("i11", Dtype::F16, 0),
        Param::t_in("i12", Dtype::F16, 0),
        Param::t_in("i13", Dtype::F16, 0),
        Param::t_in("i14", Dtype::F16, 0),
        Param::t_in("i15", Dtype::F16, 0),
        Param::sz("n"),
        Param::sz("r"),
        Param::sz("d"),
        Param::t_out("out", Dtype::F16, 2),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static CONCAT_COLS_V8_F16: KernelMeta = meta_of::<ConcatColsV8F16>();

/// `owl_concat_rows_f32` —— 同上(f32;首轮拼接)
pub struct ConcatRowsF32;

#[kernel_tags("dom.elem", "role.elem")]
impl KernelSpec for ConcatRowsF32 {
    const ENTRY: &'static str = "owl_concat_rows_f32";
    const SRC: &'static str = "cu/elems/concat.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("i0", Dtype::F32, 0),
        Param::t_in("i1", Dtype::F32, 0),
        Param::t_in("i2", Dtype::F32, 0),
        Param::t_in("i3", Dtype::F32, 0),
        Param::t_in("i4", Dtype::F32, 0),
        Param::t_in("i5", Dtype::F32, 0),
        Param::t_in("i6", Dtype::F32, 0),
        Param::t_in("i7", Dtype::F32, 0),
        Param::t_in("i8", Dtype::F32, 0),
        Param::t_in("i9", Dtype::F32, 0),
        Param::t_in("i10", Dtype::F32, 0),
        Param::t_in("i11", Dtype::F32, 0),
        Param::t_in("i12", Dtype::F32, 0),
        Param::t_in("i13", Dtype::F32, 0),
        Param::t_in("i14", Dtype::F32, 0),
        Param::t_in("i15", Dtype::F32, 0),
        Param::sz("n"),
        Param::sz("r"),
        Param::sz("d"),
        Param::t_out("out", Dtype::F32, 2),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

/// `owl_embed_f16` —— embedding 查表(ids 为 f32 张量:设备侧索引)
pub struct EmbedF16;

#[kernel_tags("dom.elem", "role.embed")]
impl KernelSpec for EmbedF16 {
    const ENTRY: &'static str = "owl_embed_f16";
    const SRC: &'static str = "cu/elems/embed_f32.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("w", Dtype::F16, 2),
        Param::t_in("ids", Dtype::F32, 0),
        Param::sz("d_dim"),
        Param::t_out("out", Dtype::F16, 2),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

/// `owl_embed_i8_f16` —— int8 embedding 查表 + per-row 反量化
/// (2026-10-22;表 = `rtn_i8_row_sym` 的 q[i8]/s[f32],输出 f16)。
/// 与 `owl_embed_f16` 同几何;向量支 `D % 8 == 0`。
pub struct EmbedI8F16;

#[kernel_tags("dom.elem", "role.embed")]
impl KernelSpec for EmbedI8F16 {
    const ENTRY: &'static str = "owl_embed_i8_f16";
    const SRC: &'static str = "cu/elems/embed_i8.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("q", Dtype::I8, 2),
        Param::t_in("s", Dtype::F32, 1),
        Param::t_in("ids", Dtype::F32, 0),
        Param::sz("d_dim"),
        Param::t_out("out", Dtype::F16, 2),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

/// `owl_argmax_f32idx_f16` —— 设备侧贪心采样(argmax;输出 f32 承载索引)
pub struct ArgmaxF32IdxF16;

#[kernel_tags("dom.elem", "role.sample", "phase.decode")]
impl KernelSpec for ArgmaxF32IdxF16 {
    const ENTRY: &'static str = "owl_argmax_f32idx_f16";
    const SRC: &'static str = "cu/elems/argmax_f16.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("x", Dtype::F16, 0),
        Param::i32("n"),
        Param::i32("offset"),
        Param::t_out("out", Dtype::F32, 1),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

/// `owl_argmax_rows_f32idx_f16` —— **逐行** argmax(一行一块,行号进 grid.y)
pub struct ArgmaxRowsF32IdxF16;

#[kernel_tags("dom.elem", "role.sample", "phase.decode")]
impl KernelSpec for ArgmaxRowsF32IdxF16 {
    const ENTRY: &'static str = "owl_argmax_rows_f32idx_f16";
    const SRC: &'static str = "cu/elems/argmax_f16.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("x", Dtype::F16, 2),
        Param::i32("n"),
        Param::i32("stride"),
        Param::t_out("out", Dtype::F32, 1),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

/// `owl_argmax_validx_f16` —— 设备侧 argmax 的 (max 值, 索引) 双输出
/// (2026-10-26 分布式 argmax:TP 词表切下合并两半表的贪心结果,
/// 不再把 4MB 半表 logits 拉回主机)。归约体与索引版同一份算术序。
pub struct ArgmaxValIdxF16;

/// `owl_argmax_validx_rows_f16` —— **逐行** (max 值, 索引)（2026-11-27）。
/// 一行一块（grid.y = rows），输出 `[rows,2]`；rows 可 > 16（旧 `Concat`
/// 只有 16 个输入槽，M2 批 verify 的 `tokv` 在 W≥3 时会越界）。
pub struct ArgmaxValIdxRowsF16;

#[kernel_tags("dom.elem", "role.sample", "phase.decode")]
impl KernelSpec for ArgmaxValIdxRowsF16 {
    const ENTRY: &'static str = "owl_argmax_validx_rows_f16";
    const SRC: &'static str = "cu/elems/argmax_f16.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("x", Dtype::F16, 2),
        Param::i32("n"),
        Param::i32("stride"),
        Param::t_out("out", Dtype::F32, 2),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

#[kernel_tags("dom.elem", "role.sample", "phase.decode")]
impl KernelSpec for ArgmaxValIdxF16 {
    const ENTRY: &'static str = "owl_argmax_validx_f16";
    const SRC: &'static str = "cu/elems/argmax_f16.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("x", Dtype::F16, 0),
        Param::i32("n"),
        Param::i32("offset"),
        Param::t_out("out", Dtype::F32, 1),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

/// `owl_topk16_f16` —— 逐行 top-16(DFlash2 草稿;单缓冲 [rows,32])
pub struct Topk16F16;

#[kernel_tags("dom.elem", "role.sample", "phase.decode")]
impl KernelSpec for Topk16F16 {
    const ENTRY: &'static str = "owl_topk16_f16";
    const SRC: &'static str = "cu/elems/dflash_topk.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("x", Dtype::F16, 2),
        Param::i32("vocab"),
        Param::t_out("out", Dtype::F32, 1),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

/// `owl_awq_dequant_u4_g32_f16` —— AWQ(int4 g32 asym) → f16（装载期反量化上卡）
pub struct AwqDequantU4G32F16;

#[kernel_tags("dom.load", "phase.load")]
impl KernelSpec for AwqDequantU4G32F16 {
    const ENTRY: &'static str = "owl_awq_dequant_u4_g32_f16";
    const SRC: &'static str = "cu/elems/awq_dequant.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("packed", Dtype::U32, 2),
        Param::t_in("scales", Dtype::F32, 2),
        Param::t_in("zp", Dtype::U32, 2),
        Param::sz("out_rows"),
        Param::sz("k"),
        Param::t_out("out", Dtype::F16, 2),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static AWQ_DEQUANT_U4_G32_F16: KernelMeta = meta_of::<AwqDequantU4G32F16>();
pub static NARROW_STRIDED_F16: KernelMeta = meta_of::<NarrowStridedF16>();
pub static GEMV_DUAL_F16: KernelMeta = meta_of::<GemvDualF16>();
pub static GEMV_I8W_F16: KernelMeta = meta_of::<GemvI8wF16>();

/// `owl_gemv_i8w_bf16` —— 同上的 **bf16 激活**变体(生产 lm_head 走这条:
/// 模型激活是 bf16,省掉两次 cast 节点;语义/几何与 f16 版逐字相同)
pub struct GemvI8wBf16;

#[kernel_tags("dom.elem", "role.gemv", "quant.int8", "feat.head", "phase.decode")]
impl KernelSpec for GemvI8wBf16 {
    const ENTRY: &'static str = "owl_gemv_i8w_bf16";
    const SRC: &'static str = "cu/elems/gemv_i8w_f16.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("w", Dtype::I8, 2),
        Param::t_in("scale", Dtype::F32, 1),
        Param::t_in("x", Dtype::BF16, 2),
        Param::i32("rows"),
        Param::i32("cols"),
        Param::t_out("y", Dtype::BF16, 2),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static GEMV_I8W_BF16: KernelMeta = meta_of::<GemvI8wBf16>();

/// `owl_gemv_i8w_mt_{f16,bf16}` —— **多 token int8 权重 GEMV**
/// (2026-10-22;spec verify M=7/8 主路)。
///
/// 与单 token 版**语义逐位相同**;差别只在调度:一个 block 一次读权重、
/// 同时算 `TOK_TILE` 个 token,`ROWS_PER_WARP=4` 让一个权重字节复用到
/// 4 行 × 8 token。`tokens` 是新增的显式标量(token tile 的边界)。
pub struct GemvI8wMtF16;

#[kernel_tags("dom.elem", "role.gemv", "quant.int8", "feat.head", "phase.decode")]
impl KernelSpec for GemvI8wMtF16 {
    const ENTRY: &'static str = "owl_gemv_i8w_mt_f16";
    const SRC: &'static str = "cu/elems/gemv_i8w_f16.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("w", Dtype::I8, 2),
        Param::t_in("scale", Dtype::F32, 1),
        Param::t_in("x", Dtype::F16, 2),
        Param::i32("rows"),
        Param::i32("cols"),
        Param::i32("tokens"),
        Param::t_out("y", Dtype::F16, 2),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static GEMV_I8W_MT_F16: KernelMeta = meta_of::<GemvI8wMtF16>();

/// 同上,bf16 激活变体(生产 target verify / lm_head 走这条)。
pub struct GemvI8wMtBf16;

#[kernel_tags("dom.elem", "role.gemv", "quant.int8", "feat.head", "phase.decode")]
impl KernelSpec for GemvI8wMtBf16 {
    const ENTRY: &'static str = "owl_gemv_i8w_mt_bf16";
    const SRC: &'static str = "cu/elems/gemv_i8w_f16.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("w", Dtype::I8, 2),
        Param::t_in("scale", Dtype::F32, 1),
        Param::t_in("x", Dtype::BF16, 2),
        Param::i32("rows"),
        Param::i32("cols"),
        Param::i32("tokens"),
        Param::t_out("y", Dtype::BF16, 2),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static GEMV_I8W_MT_BF16: KernelMeta = meta_of::<GemvI8wMtBf16>();

/// `owl_gemv_i8w_mt7_{f16,bf16}` —— **7-token 专用实例**（DFlash2 propose
/// 固定 7 行；2026-10-22）。语义/参数与 8-token 版逐字相同，仅少算第 8 行。
pub struct GemvI8wMt7F16;

#[kernel_tags("dom.elem", "role.gemv", "quant.int8", "feat.head", "phase.decode")]
impl KernelSpec for GemvI8wMt7F16 {
    const ENTRY: &'static str = "owl_gemv_i8w_mt7_f16";
    const SRC: &'static str = "cu/elems/gemv_i8w_f16.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("w", Dtype::I8, 2),
        Param::t_in("scale", Dtype::F32, 1),
        Param::t_in("x", Dtype::F16, 2),
        Param::i32("rows"),
        Param::i32("cols"),
        Param::i32("tokens"),
        Param::t_out("y", Dtype::F16, 2),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static GEMV_I8W_MT7_F16: KernelMeta = meta_of::<GemvI8wMt7F16>();

/// 同上，bf16 激活变体。
pub struct GemvI8wMt7Bf16;

#[kernel_tags("dom.elem", "role.gemv", "quant.int8", "feat.head", "phase.decode")]
impl KernelSpec for GemvI8wMt7Bf16 {
    const ENTRY: &'static str = "owl_gemv_i8w_mt7_bf16";
    const SRC: &'static str = "cu/elems/gemv_i8w_f16.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("w", Dtype::I8, 2),
        Param::t_in("scale", Dtype::F32, 1),
        Param::t_in("x", Dtype::BF16, 2),
        Param::i32("rows"),
        Param::i32("cols"),
        Param::i32("tokens"),
        Param::t_out("y", Dtype::BF16, 2),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static GEMV_I8W_MT7_BF16: KernelMeta = meta_of::<GemvI8wMt7Bf16>();

// ============================================================================
// W8A8 head:per-token 激活量化 + dp4a 多 token GEMV(2026-10-22)
// ============================================================================

/// `owl_quant_i8_act_scale_{f16,bf16}` —— 每 token absmax → f32 scale。
pub struct QuantI8ActScaleF16;

#[kernel_tags("dom.elem", "role.elem", "quant.int8", "feat.head", "phase.decode")]
impl KernelSpec for QuantI8ActScaleF16 {
    const ENTRY: &'static str = "owl_quant_i8_act_scale_f16";
    const SRC: &'static str = "cu/elems/quant_i8_act.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("x", Dtype::F16, 2),
        Param::i32("rows"),
        Param::i32("cols"),
        Param::t_out("scale", Dtype::F32, 1),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static QUANT_I8_ACT_SCALE_F16: KernelMeta = meta_of::<QuantI8ActScaleF16>();

pub struct QuantI8ActScaleBf16;

#[kernel_tags("dom.elem", "role.elem", "quant.int8", "feat.head", "phase.decode")]
impl KernelSpec for QuantI8ActScaleBf16 {
    const ENTRY: &'static str = "owl_quant_i8_act_scale_bf16";
    const SRC: &'static str = "cu/elems/quant_i8_act.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("x", Dtype::BF16, 2),
        Param::i32("rows"),
        Param::i32("cols"),
        Param::t_out("scale", Dtype::F32, 1),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static QUANT_I8_ACT_SCALE_BF16: KernelMeta = meta_of::<QuantI8ActScaleBf16>();

/// `owl_quant_i8_act_q_{f16,bf16}` —— 吃 scale,写 RN-even i8。
pub struct QuantI8ActQF16;

#[kernel_tags("dom.elem", "role.elem", "quant.int8", "feat.head", "phase.decode")]
impl KernelSpec for QuantI8ActQF16 {
    const ENTRY: &'static str = "owl_quant_i8_act_q_f16";
    const SRC: &'static str = "cu/elems/quant_i8_act.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("x", Dtype::F16, 2),
        Param::t_in("scale", Dtype::F32, 1),
        Param::i32("rows"),
        Param::i32("cols"),
        Param::t_out("q", Dtype::I8, 2),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static QUANT_I8_ACT_Q_F16: KernelMeta = meta_of::<QuantI8ActQF16>();

pub struct QuantI8ActQBf16;

#[kernel_tags("dom.elem", "role.elem", "quant.int8", "feat.head", "phase.decode")]
impl KernelSpec for QuantI8ActQBf16 {
    const ENTRY: &'static str = "owl_quant_i8_act_q_bf16";
    const SRC: &'static str = "cu/elems/quant_i8_act.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("x", Dtype::BF16, 2),
        Param::t_in("scale", Dtype::F32, 1),
        Param::i32("rows"),
        Param::i32("cols"),
        Param::t_out("q", Dtype::I8, 2),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static QUANT_I8_ACT_Q_BF16: KernelMeta = meta_of::<QuantI8ActQBf16>();

/// `owl_gemv_i8w_a8_mt{,_7}_{f16,bf16}` —— W8A8 dp4a 多头 GEMV。
macro_rules! gemv_i8w_a8_spec {
    ($name:ident, $entry:literal, $src_ty:ident) => {
        pub struct $name;
        #[kernel_tags("dom.elem", "role.gemv", "quant.int8", "feat.head", "phase.decode")]
        impl KernelSpec for $name {
            const ENTRY: &'static str = $entry;
            const SRC: &'static str = "cu/elems/gemv_i8w_a8.cu";
            const PARAMS: &'static [Param] = &[
                Param::t_in("w", Dtype::I8, 2),
                Param::t_in("sw", Dtype::F32, 1),
                Param::t_in("xq", Dtype::I8, 2),
                Param::t_in("sx", Dtype::F32, 1),
                Param::i32("rows"),
                Param::i32("cols"),
                Param::i32("tokens"),
                Param::t_out("y", Dtype::$src_ty, 2),
            ];
            const LAWS: &'static [Law] = &[Law::OutputFinite];
            const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
            const DETERMINISM: Determinism = Determinism::Deterministic;
        }
    };
}

gemv_i8w_a8_spec!(GemvI8wA8MtF16, "owl_gemv_i8w_a8_mt_f16", F16);
gemv_i8w_a8_spec!(GemvI8wA8MtBf16, "owl_gemv_i8w_a8_mt_bf16", BF16);
gemv_i8w_a8_spec!(GemvI8wA8Mt7F16, "owl_gemv_i8w_a8_mt7_f16", F16);
gemv_i8w_a8_spec!(GemvI8wA8Mt7Bf16, "owl_gemv_i8w_a8_mt7_bf16", BF16);

pub static GEMV_I8W_A8_MT_F16: KernelMeta = meta_of::<GemvI8wA8MtF16>();
pub static GEMV_I8W_A8_MT_BF16: KernelMeta = meta_of::<GemvI8wA8MtBf16>();
pub static GEMV_I8W_A8_MT7_F16: KernelMeta = meta_of::<GemvI8wA8Mt7F16>();
pub static GEMV_I8W_A8_MT7_BF16: KernelMeta = meta_of::<GemvI8wA8Mt7Bf16>();

/// `owl_gemm_i8w_a8_tc_{f16,bf16}` —— **W8A8 多头 int8 Tensor Core**
/// (`mma.sync.m16n8k32.s8s8s32`;SM86 有 int8 TC、没有 fp8 TC)。
///
/// 语义与 dp4a 版**逐位相同**(同一个 int8 点积、同一个 per-token scale);
/// 区别是权重走 64 行/CTA 的 shared 暂存 + 16B 连续装载,不再每 warp 散读。
/// `tokens` 仍为显式标量(2..=8;M 固定补到 16)。
macro_rules! gemm_i8w_a8_tc_spec {
    ($name:ident, $entry:literal, $src_ty:ident) => {
        pub struct $name;
        #[kernel_tags("dom.elem", "role.gemv", "quant.int8", "feat.head", "phase.decode")]
        impl KernelSpec for $name {
            const ENTRY: &'static str = $entry;
            const SRC: &'static str = "cu/elems/gemm_i8w_a8_tc.cu";
            const PARAMS: &'static [Param] = &[
                Param::t_in("w", Dtype::I8, 2),
                Param::t_in("sw", Dtype::F32, 1),
                Param::t_in("q", Dtype::I8, 2),
                Param::t_in("sx", Dtype::F32, 1),
                Param::i32("rows"),
                Param::i32("cols"),
                Param::i32("tokens"),
                Param::t_out("y", Dtype::$src_ty, 2),
            ];
            const LAWS: &'static [Law] = &[Law::OutputFinite];
            const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
            const DETERMINISM: Determinism = Determinism::Deterministic;
        }
    };
}

gemm_i8w_a8_tc_spec!(GemmI8wA8TcF16, "owl_gemm_i8w_a8_tc_f16", F16);
gemm_i8w_a8_tc_spec!(GemmI8wA8TcBf16, "owl_gemm_i8w_a8_tc_bf16", BF16);

pub static GEMM_I8W_A8_TC_F16: KernelMeta = meta_of::<GemmI8wA8TcF16>();
pub static GEMM_I8W_A8_TC_BF16: KernelMeta = meta_of::<GemmI8wA8TcBf16>();

/// `owl_gemm_i8w_a8_tc_mt_{f16,bf16}` — **W8A8 的 M 分块版**（BM=64 / BN=128）。
///
/// 与单块版同算术（int8 × int8 → int32，epilogue 乘 `sw[r]·sx[t]`）；
/// 区别只在 M 方向分块 + 每 warp 2 个 n8（A fragment 复用 2×）。
macro_rules! gemm_i8w_a8_tc_mt_spec {
    ($name:ident, $entry:literal, $src_ty:ident) => {
        pub struct $name;
        #[kernel_tags("dom.elem", "role.gemv", "quant.int8", "phase.prefill")]
        impl KernelSpec for $name {
            const ENTRY: &'static str = $entry;
            const SRC: &'static str = "cu/elems/gemm_i8w_a8_tc.cu";
            const PARAMS: &'static [Param] = &[
                Param::t_in("w", Dtype::I8, 2),
                Param::t_in("sw", Dtype::F32, 1),
                Param::t_in("q", Dtype::I8, 2),
                Param::t_in("sx", Dtype::F32, 1),
                Param::i32("rows"),
                Param::i32("cols"),
                Param::i32("tokens"),
                Param::t_out("y", Dtype::$src_ty, 2),
            ];
            const LAWS: &'static [Law] = &[Law::OutputFinite];
            const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
            const DETERMINISM: Determinism = Determinism::Deterministic;
        }
    };
}

gemm_i8w_a8_tc_mt_spec!(GemmI8wA8TcMtF16, "owl_gemm_i8w_a8_tc_mt_f16", F16);
gemm_i8w_a8_tc_mt_spec!(GemmI8wA8TcMtBf16, "owl_gemm_i8w_a8_tc_mt_bf16", BF16);

pub static GEMM_I8W_A8_TC_MT_F16: KernelMeta = meta_of::<GemmI8wA8TcMtF16>();
pub static GEMM_I8W_A8_TC_MT_BF16: KernelMeta = meta_of::<GemmI8wA8TcMtBf16>();

/// `owl_gemm_i8w_a16_tc_{f16,bf16}` —— **W8A16 多头 f16/bf16 Tensor Core**
///
/// HBM 读 int8 权重;B 在 shared 仍是 int8,MMA fragment 在寄存器里
/// `int8 → half/bf16`。激活保持 f16/bf16,不做 W8A8 的激活量化。
/// 目标 = Marlin W4A16 同款“压缩读 + 近端反量化”流水,但权重是 8-bit。
macro_rules! gemm_i8w_a16_tc_spec {
    ($name:ident, $entry:literal, $src_ty:ident) => {
        pub struct $name;
        #[kernel_tags("dom.elem", "role.gemv", "quant.int8", "feat.head", "phase.decode")]
        impl KernelSpec for $name {
            const ENTRY: &'static str = $entry;
            const SRC: &'static str = "cu/elems/gemm_i8w_a16_tc.cu";
            const PARAMS: &'static [Param] = &[
                Param::t_in("w", Dtype::I8, 2),
                Param::t_in("sw", Dtype::F32, 1),
                Param::t_in("x", Dtype::$src_ty, 2),
                Param::i32("rows"),
                Param::i32("cols"),
                Param::i32("tokens"),
                Param::t_out("y", Dtype::$src_ty, 2),
            ];
            const LAWS: &'static [Law] = &[Law::OutputFinite];
            const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
            const DETERMINISM: Determinism = Determinism::Deterministic;
        }
    };
}

gemm_i8w_a16_tc_spec!(GemmI8wA16TcF16, "owl_gemm_i8w_a16_tc_f16", F16);
gemm_i8w_a16_tc_spec!(GemmI8wA16Tc32F16, "owl_gemm_i8w_a16_tc32_f16", F16);
gemm_i8w_a16_tc_spec!(GemmI8wA16TcBf16, "owl_gemm_i8w_a16_tc_bf16", BF16);

pub static GEMM_I8W_A16_TC_F16: KernelMeta = meta_of::<GemmI8wA16TcF16>();
pub static GEMM_I8W_A16_TC32_F16: KernelMeta = meta_of::<GemmI8wA16Tc32F16>();
pub static GEMM_I8W_A16_TC_BF16: KernelMeta = meta_of::<GemmI8wA16TcBf16>();

/// `owl_gemm_i8w_a16_tc_mt_{f16,bf16}` — **W8A16 多头 GEMM 的 M 分块版**
///
/// 与上一条**同一条算术**（int8 权重在 shared、MMA fragment 寄存器里展开、
/// 激活不量化）；区别只在 M 方向分块：一个 CTA 吃 64 行 token，权重 tile
/// 服务 64 行 ⇒ prefill 大 m 不必再退到 f16 备份权重。
///
/// 契约与单块版逐字相同（aux = [rows, cols, tokens]）。
macro_rules! gemm_i8w_a16_tc_mt_spec {
    ($name:ident, $entry:literal, $src_ty:ident) => {
        pub struct $name;
        #[kernel_tags("dom.elem", "role.gemv", "quant.int8", "feat.head", "phase.prefill")]
        impl KernelSpec for $name {
            const ENTRY: &'static str = $entry;
            const SRC: &'static str = "cu/elems/gemm_i8w_a16_tc.cu";
            const PARAMS: &'static [Param] = &[
                Param::t_in("w", Dtype::I8, 2),
                Param::t_in("sw", Dtype::F32, 1),
                Param::t_in("x", Dtype::$src_ty, 2),
                Param::i32("rows"),
                Param::i32("cols"),
                Param::i32("tokens"),
                Param::t_out("y", Dtype::$src_ty, 2),
            ];
            const LAWS: &'static [Law] = &[Law::OutputFinite];
            const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
            const DETERMINISM: Determinism = Determinism::Deterministic;
        }
    };
}

gemm_i8w_a16_tc_mt_spec!(GemmI8wA16TcMtF16, "owl_gemm_i8w_a16_tc_mt_f16", F16);
gemm_i8w_a16_tc_mt_spec!(GemmI8wA16TcMtBf16, "owl_gemm_i8w_a16_tc_mt_bf16", BF16);

pub static GEMM_I8W_A16_TC_MT_F16: KernelMeta = meta_of::<GemmI8wA16TcMtF16>();
pub static GEMM_I8W_A16_TC_MT_BF16: KernelMeta = meta_of::<GemmI8wA16TcMtBf16>();

/// `owl_gemm_f8w_a16_tc_mt_{f16,bf16}` —— **FP8(e4m3) 块缩放 W8A16 GEMM**
/// （2026-12-04；Qwen4 官方 checkpoint 的 expert 权重形态）。
///
/// 权重是 **e4m3 位模式 + 128×128 的 `weight_scale_inv`**，不是 int8 数值；
/// 因此 scale 是 `[ceil(rows/128), ceil(cols/128)]` 的**块网格**，不是
/// `gemm_i8w_*` 的 per-row `sw[rows]`。核内按 BK=64（整除 128）取本 tile 的
/// 唯一标量，在 MMA fragment 组装处把 `e4m3 → half` 后乘上（sm86 无 fp8 MMA）。
///
/// 约束（核内 assert 与 driver 同源）：`cols % 128 == 0`、`tokens >= 1`。
macro_rules! gemm_f8w_a16_tc_mt_spec {
    ($name:ident, $entry:literal, $src_ty:ident) => {
        pub struct $name;
        #[kernel_tags("dom.elem", "role.gemm", "phase.prefill", "phase.decode")]
        impl KernelSpec for $name {
            const ENTRY: &'static str = $entry;
            const SRC: &'static str = "cu/elems/gemm_f8w_a16_tc.cu";
            const PARAMS: &'static [Param] = &[
                Param::t_in("w", Dtype::F8E4M3, 2),
                Param::t_in("s", Dtype::F32, 2),
                Param::t_in("x", Dtype::$src_ty, 2),
                Param::i32("rows"),
                Param::i32("cols"),
                Param::i32("tokens"),
                Param::i32("nkb"),
                Param::t_out("y", Dtype::$src_ty, 2),
            ];
            const LAWS: &'static [Law] = &[Law::OutputFinite];
            const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
            const DETERMINISM: Determinism = Determinism::Deterministic;
        }
    };
}

gemm_f8w_a16_tc_mt_spec!(GemmF8wA16TcMtF16, "owl_gemm_f8w_a16_tc_mt_f16", F16);
gemm_f8w_a16_tc_mt_spec!(GemmF8wA16TcMtBf16, "owl_gemm_f8w_a16_tc_mt_bf16", BF16);
gemm_f8w_a16_tc_mt_spec!(GemmF8wLinA16TcMtF16, "owl_gemm_f8w_lin_a16_tc_mt_f16", F16);
gemm_f8w_a16_tc_mt_spec!(GemmF8wLinA16TcMtBf16, "owl_gemm_f8w_lin_a16_tc_mt_bf16", BF16);

pub static GEMM_F8W_A16_TC_MT_F16: KernelMeta = meta_of::<GemmF8wA16TcMtF16>();
pub static GEMM_F8W_A16_TC_MT_BF16: KernelMeta = meta_of::<GemmF8wA16TcMtBf16>();
pub static GEMM_F8W_LIN_A16_TC_MT_F16: KernelMeta = meta_of::<GemmF8wLinA16TcMtF16>();
pub static GEMM_F8W_LIN_A16_TC_MT_BF16: KernelMeta = meta_of::<GemmF8wLinA16TcMtBf16>();

/// `owl_gemm_f8w_a16_tc_smallm_f16` —— **dense block-FP8 小 m 张量核 GEMM**
/// （tokens 1..=8；线性正规编码，BN=32/BK=64/K 4 组 16 warp；driver 按
/// rows/cols 同一语义键分派到 `_b8` / `_g8` / 本档）。
pub struct GemmF8wA16TcSmallmF16;
#[kernel_tags("dom.elem", "role.gemm", "phase.decode", "phase.prefill")]
impl KernelSpec for GemmF8wA16TcSmallmF16 {
    const ENTRY: &'static str = "owl_gemm_f8w_a16_tc_smallm_f16";
    const SRC: &'static str = "cu/elems/gemm_f8w_a16_tc.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("w", Dtype::F8E4M3, 2),
        Param::t_in("s", Dtype::F32, 2),
        Param::t_in("x", Dtype::F16, 2),
        Param::i32("rows"),
        Param::i32("cols"),
        Param::i32("tokens"),
        Param::i32("nkb"),
        Param::t_out("y", Dtype::F16, 2),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}
pub static GEMM_F8W_A16_TC_SMALLM_F16: KernelMeta = meta_of::<GemmF8wA16TcSmallmF16>();

/// 小行数档（BN=8，128 线程，grid=rows/8）—— 同参数面，查同一个 driver 语义键。
pub struct GemmF8wA16TcSmallmF16B8;
#[kernel_tags("dom.elem", "role.gemm", "phase.decode", "phase.prefill")]
impl KernelSpec for GemmF8wA16TcSmallmF16B8 {
    const ENTRY: &'static str = "owl_gemm_f8w_a16_tc_smallm_f16_b8";
    const SRC: &'static str = "cu/elems/gemm_f8w_a16_tc.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("w", Dtype::F8E4M3, 2),
        Param::t_in("s", Dtype::F32, 2),
        Param::t_in("x", Dtype::F16, 2),
        Param::i32("rows"),
        Param::i32("cols"),
        Param::i32("tokens"),
        Param::i32("nkb"),
        Param::t_out("y", Dtype::F16, 2),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}
pub static GEMM_F8W_A16_TC_SMALLM_F16_B8: KernelMeta = meta_of::<GemmF8wA16TcSmallmF16B8>();

/// 中等行数档（BN=32，K 分 8 组，1024 线程，动态 shared 67584B）。
pub struct GemmF8wA16TcSmallmF16G8;
#[kernel_tags("dom.elem", "role.gemm", "phase.decode", "phase.prefill")]
impl KernelSpec for GemmF8wA16TcSmallmF16G8 {
    const ENTRY: &'static str = "owl_gemm_f8w_a16_tc_smallm_f16_g8";
    const SRC: &'static str = "cu/elems/gemm_f8w_a16_tc.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("w", Dtype::F8E4M3, 2),
        Param::t_in("s", Dtype::F32, 2),
        Param::t_in("x", Dtype::F16, 2),
        Param::i32("rows"),
        Param::i32("cols"),
        Param::i32("tokens"),
        Param::i32("nkb"),
        Param::t_out("y", Dtype::F16, 2),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}
pub static GEMM_F8W_A16_TC_SMALLM_F16_G8: KernelMeta = meta_of::<GemmF8wA16TcSmallmF16G8>();

/// `owl_gemv_f8w_f16` —— **FP8(e4m3) 块缩放 W8A16 GEMV**（decode 形态）。
///
/// 与 MT GEMM **同一算术**（e4m3 × 128×128 块缩放 × f16 激活 → f32 累加），
/// 但走带宽形态：一 warp 一行、16 B/lane、x 行落 shared 供块内 8 warp 共用。
/// MT GEMM 在 tokens=1 时只有 `rows/128` 个 CTA（[1024,2048] 只有 8 个 SM），
/// 实测 127 µs；本核把并行度铺到 `rows/8` 个 CTA。
///
/// 约束：`cols % 128 == 0`；动态 shared = `cols × 2 B`。
pub struct GemvF8wF16;

#[kernel_tags("dom.elem", "role.gemv", "phase.decode")]
impl KernelSpec for GemvF8wF16 {
    const ENTRY: &'static str = "owl_gemv_f8w_f16";
    const SRC: &'static str = "cu/elems/gemv_f8w_f16.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("w", Dtype::F8E4M3, 2),
        Param::t_in("s", Dtype::F32, 2),
        Param::t_in("x", Dtype::F16, 2),
        Param::i32("rows"),
        Param::i32("cols"),
        Param::i32("tokens"),
        Param::i32("nkb"),
        Param::i32("qsplit"),
        Param::t_out("y", Dtype::F16, 2),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static GEMV_F8W_F16: KernelMeta = meta_of::<GemvF8wF16>();

/// `owl_gemv_f8w_lin_f16` —— dense block-FP8 专用（线性正规编码 LUT）；
/// 语义/几何与 `GemvF8wF16` 完全相同，只是权重编码解码走线性正规式。
pub struct GemvF8wLinF16;
#[kernel_tags("dom.elem", "role.gemv", "phase.decode")]
impl KernelSpec for GemvF8wLinF16 {
    const ENTRY: &'static str = "owl_gemv_f8w_lin_f16";
    const SRC: &'static str = "cu/elems/gemv_f8w_f16.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("w", Dtype::F8E4M3, 2),
        Param::t_in("s", Dtype::F32, 2),
        Param::t_in("x", Dtype::F16, 2),
        Param::i32("rows"),
        Param::i32("cols"),
        Param::i32("tokens"),
        Param::i32("nkb"),
        Param::i32("qsplit"),
        Param::t_out("y", Dtype::F16, 2),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}
pub static GEMV_F8W_LIN_F16: KernelMeta = meta_of::<GemvF8wLinF16>();

/// `owl_gemv_f8w_f16_multi` —— **dense block-FP8 小 m（2..=8）按行铺开 GEMV**：
/// 4 warp/CTA 各管 1 行（grid=rows/4），权重只读一次，x 512-K 分块进 shared；
/// 权重编码 = dense 线性正规码（`owl_f8g_to_f_lin`）。
pub struct GemvF8wF16Multi;

#[kernel_tags("dom.elem", "role.gemv", "phase.decode")]
impl KernelSpec for GemvF8wF16Multi {
    const ENTRY: &'static str = "owl_gemv_f8w_f16_multi";
    const SRC: &'static str = "cu/elems/gemv_f8w_f16.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("w", Dtype::F8E4M3, 2),
        Param::t_in("s", Dtype::F32, 2),
        Param::t_in("x", Dtype::F16, 2),
        Param::i32("rows"),
        Param::i32("cols"),
        Param::i32("tokens"),
        Param::i32("nkb"),
        Param::t_out("y", Dtype::F16, 2),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static GEMV_F8W_F16_MULTI: KernelMeta = meta_of::<GemvF8wF16Multi>();

/// `owl_moe_expert_gemm_f8w_f16` —— **MoE grouped expert GEMM**（prefill 形态）。
///
/// 与 MT GEMM 同一套 tile 算术；`grid = (ceil(rows/128), E)`，`blockIdx.y` =
/// **expert**，token 段由 `off[e]..off[e+1]` 在设备上取（块内按 BM 循环），
/// 权重/缩放按 expert 偏移。**没有 host 回读、没有 per-expert 动态 grid**
/// （模型层是纯图构建，forward 里不能有 D2H）。
///
/// `rows` = **单 expert** 的行数；bank 布局 = `[E*rows, cols]`。
pub struct MoeExpertGemmF8wF16;

#[kernel_tags("dom.elem", "role.gemm", "phase.prefill")]
impl KernelSpec for MoeExpertGemmF8wF16 {
    const ENTRY: &'static str = "owl_moe_expert_gemm_f8w_f16";
    const SRC: &'static str = "cu/elems/gemm_f8w_a16_tc.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("xe", Dtype::F16, 2),
        Param::t_in("off", Dtype::F32, 1),
        Param::t_in("w", Dtype::F8E4M3, 2),
        Param::t_in("s", Dtype::F32, 2),
        Param::i32("n"),
        Param::i32("rows"),
        Param::i32("cols"),
        Param::i32("nkb"),
        Param::i32("e"),
        Param::t_out("ye", Dtype::F16, 2),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static MOE_EXPERT_GEMM_F8W_F16: KernelMeta = meta_of::<MoeExpertGemmF8wF16>();

/// `owl_moe_expert_gemv_f8w_f16` —— **MoE expert GEMV**（decode 形态）。
///
/// `grid = (行块, n)`，`blockIdx.y` = dispatch 行；expert 由 `off[E+1]` 二分
/// 查出（decode 时每个 expert 通常 1~2 个 token ⇒ MT GEMM 的 BM=64 补零浪费
/// 30~60×）。
pub struct MoeExpertGemvF8wF16;

#[kernel_tags("dom.elem", "role.gemv", "phase.decode")]
impl KernelSpec for MoeExpertGemvF8wF16 {
    const ENTRY: &'static str = "owl_moe_expert_gemv_f8w_f16";
    const SRC: &'static str = "cu/elems/gemv_f8w_f16.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("xe", Dtype::F16, 2),
        Param::t_in("off", Dtype::F32, 1),
        Param::t_in("w", Dtype::F8E4M3, 2),
        Param::t_in("s", Dtype::F32, 2),
        Param::i32("n"),
        Param::i32("rows"),
        Param::i32("cols"),
        Param::i32("nkb"),
        Param::i32("e"),
        Param::i32("qsplit"),
        // 历史修正(2026-12-10)：原先这里还声明了 `rpw`，但
        // `owl_moe_expert_gemv_f8w_f16` 的形参表（gemv_f8w_f16.cu）**没有**它，
        // 调用点也只传 6 个标量 ⇒ 每次 lowering 都撞 C2 契约断言
        // （lower_kernel: 签名标量槽 7 != 标量参数 6）—— 全驻留 FP8 bank 的
        // decode GEMV 一直不可发射（被 `gpu_routed_forward_matches_cpu_reference`
        // 抓到）。以核签名为准：删掉多余声明。
        Param::t_out("ye", Dtype::F16, 2),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static MOE_EXPERT_GEMV_F8W_F16: KernelMeta = meta_of::<MoeExpertGemvF8wF16>();

/// `owl_moe_expert_gemm_w4a16_f16` —— **MoE grouped expert W4A16 GEMM**
/// （AWQ-INT4 / pack-quantized g32 非对称；prefill 形态）。
///
/// 与 `MoeExpertGemmF8wF16` 同构（`grid = (ceil(rows/128), E)`，`blockIdx.y`
/// = expert，token 段由 `off[e]..off[e+1]` 设备端取）。B 侧 = 4bit nibble
/// （文件里是 `q-8` 的 int4 补码）+ per-(out,k32) BF16 scale + int4-packed
/// zero point；A 侧仍是 F16（W4A16，不做 int8 激活）。
///
/// `groups = cols/32`；`zp` 是 `[E·ceil(rows/8), groups]` U32（每 word 沿
/// out 压 8 个 int4，LSB 先）。
pub struct MoeExpertGemmW4a16F16;

#[kernel_tags("dom.elem", "role.gemm", "phase.prefill", "quant.w4a16", "quant.awq")]
impl KernelSpec for MoeExpertGemmW4a16F16 {
    const ENTRY: &'static str = "owl_moe_expert_gemm_w4a16_f16";
    const SRC: &'static str = "cu/elems/moe_expert_w4a16.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("xe", Dtype::F16, 2),
        Param::t_in("off", Dtype::F32, 1),
        // 4bit 打包权重（U8 = 2 nibble/字节，LSB 先）
        Param::t_in("w", Dtype::U8, 2),
        Param::t_in("s", Dtype::BF16, 2),
        Param::t_in("zp", Dtype::U32, 2),
        Param::i32("n"),
        Param::i32("rows"),
        Param::i32("cols"),
        Param::i32("groups"),
        Param::i32("e"),
        // 收尾行映射（可空语义：调用点总传实块，`scatter=false` 时核内忽略）
        Param::t_in("row_map", Dtype::U32, 1),
        // A 行来源映射（F32 [n]；`gsrc=0` 时不读）—— gather 折进 GEMM
        Param::t_in("src_row", Dtype::F32, 1),
        Param::t_out("ye", Dtype::F16, 2),
        Param::i32("scatter"),
        Param::i32("gsrc"),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static MOE_EXPERT_GEMM_W4A16_F16: KernelMeta = meta_of::<MoeExpertGemmW4a16F16>();

/// `owl_moe_expert_gemm_w4a16_v2_f16` —— **down 投影 v2**（2026-12-08）：
/// 单级 smem（raw nibble，BK=256 = 每行整 cache line）+ 下一级进寄存器预取，
/// A 只存 8 行（`(g+8)&7` 别名）+ scale/zp 进寄存器；`row_map`/`src_row` 两臂保留。
///
/// 与 v1 **逐位一致**（`crates/kernels/tests/moe_expert_down_bench.rs`：
/// rows=2048/cols=512/T=5/D=34，v1 46.3 µs → v2 30.6 µs，0/81920 逐位同，
/// 恒等 scatter/gather 三臂亦 0 差异）。前提：`cols % 256 == 0 && (cols/32) % 8 == 0 && rows % 32 == 0`。
pub struct MoeExpertGemmW4a16V2F16;

#[kernel_tags("dom.elem", "role.gemm", "phase.decode", "quant.w4a16", "quant.awq")]
impl KernelSpec for MoeExpertGemmW4a16V2F16 {
    const ENTRY: &'static str = "owl_moe_expert_gemm_w4a16_v2_f16";
    const SRC: &'static str = "cu/elems/moe_expert_w4a16_v2.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("xe", Dtype::F16, 2),
        Param::t_in("off", Dtype::F32, 1),
        Param::t_in("w", Dtype::U8, 2),
        Param::t_in("s", Dtype::BF16, 2),
        Param::t_in("zp", Dtype::U32, 2),
        Param::i32("n"),
        Param::i32("rows"),
        Param::i32("cols"),
        Param::i32("groups"),
        Param::i32("e"),
        Param::t_in("row_map", Dtype::U32, 1),
        Param::t_in("src_row", Dtype::F32, 1),
        Param::t_out("ye", Dtype::F16, 2),
        Param::i32("scatter_mode"),
        Param::i32("gsrc"),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static MOE_EXPERT_GEMM_W4A16_V2_F16: KernelMeta = meta_of::<MoeExpertGemmW4a16V2F16>();

/// `owl_dense_gemm_w4a16_g32_f16` —— **dense 单矩阵 W4A16（g32 bank，f16 scale）**。
///
/// 与 [`MoeExpertGemmW4a16V2F16`] **同一份 tile body**（`.cu` 里 `gud_body<1>`，
/// 编译期内联）⇒ 只差三处：E≡1（无 `off`）、无 `row_map`/`src_row`、
/// scale 是 **f16**（dense g32 bank 由装载面 `pack_scales_into` 产出 f16 字节；
/// 专家 bank 是检查点原样 bf16 —— 那个口径留在①）。
///
/// 消费者 = 装载期为「小矩阵」留了 g32 bank 的 dense 层（`Linear::g32_bank`）：
/// `hc up`(8192×256) 实测 3.8 µs/发 vs marlin 9.0（`moe_expert_down_bench`）。
pub struct DenseGemmW4a16G32F16;

#[kernel_tags("dom.elem", "role.gemm", "phase.decode", "quant.w4a16", "quant.awq")]
impl KernelSpec for DenseGemmW4a16G32F16 {
    const ENTRY: &'static str = "owl_dense_gemm_w4a16_g32_f16";
    const SRC: &'static str = "cu/elems/moe_expert_w4a16_v2.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("xe", Dtype::F16, 2),
        // 线 dtype = **U32**（与 marlin 臂共用源键 `.packed_raw`：[rows, cols/8] 词）；
        // 核内按 u8 看（ct 词 = 同行 8 个 k，LSB = 偶 k）
        Param::t_in("w", Dtype::U32, 2),
        Param::t_in("s", Dtype::F16, 2),
        Param::t_in("zp", Dtype::U32, 2),
        Param::i32("n"),
        Param::i32("rows"),
        Param::i32("cols"),
        Param::i32("groups"),
        Param::t_out("ye", Dtype::F16, 2),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

/// `owl_gemv_w4a16_g32_f16` —— **W4A16 g32 的 m=1 专用 GEMV**（2026-12-10）。
///
/// 为什么单独一个核：marlin 是 persistent GEMM（`blocks = sms`，
/// 工作量 = `(n/tile_n)×ceil(m/16)`），m=1 时窄 n 形状只有 2–16 个 tile
/// ⇒ 84 个 SM 里 2–10% 有活（实测 `hc down 256×8192` 只有 77 GB/s = 7.6% 峰值），
/// 且我们这条 FFI 面没有 split-k ⇒ 深 k 切不开。
/// 本核 = 一行一 warp（骨架与 `gemv_i8w_f16` 同族，lm_head 用它跑到 945 GB/s）：
/// 每 lane 16 B = 32 nibble = **恰好一个 g32 组** ⇒ scale/zp 各一次，
/// x 先落 shared 块内共用，fp32 累加 + 5 步 warp 归约。
///
/// 实测（`dense_w4_gemv_bench`，m=1）：k/v 512×2048 **4.33 µs vs marlin 8.61（2.0×）**、
/// hc down 256×8192 **8.49 vs 14.41（1.7×）**、shared gate_up 5.45 vs 6.31；
/// 宽 n（8192/4096/2048×4096）不如 marlin ⇒ 分派只在窄 n 形状用它。
pub struct DenseGemvW4a16G32F16;

#[kernel_tags("dom.elem", "role.gemv", "phase.decode", "quant.w4a16", "quant.awq")]
impl KernelSpec for DenseGemvW4a16G32F16 {
    const ENTRY: &'static str = "owl_gemv_w4a16_g32_f16";
    const SRC: &'static str = "cu/elems/dense_gemv_w4a16_g32.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("w", Dtype::U32, 2), // [rows, cols/8] nibble（LSB = 偶 k）
        Param::t_in("s", Dtype::F16, 2), // [rows, groups]
        Param::t_in("z", Dtype::U32, 2), // [ceil(rows/8), groups]
        Param::t_in("x", Dtype::F16, 2), // [tokens, cols]
        Param::i32("rows"),
        Param::i32("cols"),
        Param::t_out("y", Dtype::F16, 2), // [tokens, rows]
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static DENSE_GEMV_W4A16_G32_F16: KernelMeta = meta_of::<DenseGemvW4a16G32F16>();

/// `owl_gemv_w4a16_g32_g_f16` —— 同上的 **x 直读 global** 版（2026-12-10 定谳：
/// 把 x 灌 shared 是纯浪费 —— 每 block 灌整行、block 越多放大越多，
/// hc down 实测 8.58 µs；去掉 staging 后 **5.98 µs**，且宽 n 也追平 marlin：
/// in_proj_z 7.33 vs 8.02、o/out 7.78 vs 8.07、in_proj_qkv 14.53 vs 14.64）。
/// x 只有几 KB、全部 block 读同一份 ⇒ 住 L2；warp 内 lane 的 32 half 连成 64 B。
pub struct DenseGemvW4a16G32GF16;

#[kernel_tags("dom.elem", "role.gemv", "phase.decode", "quant.w4a16", "quant.awq")]
impl KernelSpec for DenseGemvW4a16G32GF16 {
    const ENTRY: &'static str = "owl_gemv_w4a16_g32_g_f16";
    const SRC: &'static str = "cu/elems/dense_gemv_w4a16_g32.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("w", Dtype::U32, 2),
        Param::t_in("s", Dtype::F16, 2),
        Param::t_in("z", Dtype::U32, 2),
        Param::t_in("x", Dtype::F16, 2),
        Param::i32("rows"),
        Param::i32("cols"),
        Param::t_out("y", Dtype::F16, 2),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static DENSE_GEMV_W4A16_G32_G_F16: KernelMeta = meta_of::<DenseGemvW4a16G32GF16>();
/// `owl_gemv_w4a16_g32_g_silu_f16` —— 同上 **+ scale·silu epilogue**
/// （2026-12-10，HC down 专用：干掉链上 `owl_scale_silu_f16` 一发；
/// 核内复现旧链三次 f16 舍入 ⇒ 与旧链逐字节相同）。
pub struct DenseGemvW4a16G32GSiluF16;

#[kernel_tags("dom.elem", "role.gemv", "phase.decode", "quant.w4a16", "quant.awq")]
impl KernelSpec for DenseGemvW4a16G32GSiluF16 {
    const ENTRY: &'static str = "owl_gemv_w4a16_g32_g_silu_f16";
    const SRC: &'static str = "cu/elems/dense_gemv_w4a16_g32.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("w", Dtype::U32, 2),
        Param::t_in("s", Dtype::F16, 2),
        Param::t_in("z", Dtype::U32, 2),
        Param::t_in("x", Dtype::F16, 2),
        Param::i32("rows"),
        Param::i32("cols"),
        Param::f32("escale"),
        Param::t_out("y", Dtype::F16, 2),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static DENSE_GEMV_W4A16_G32_G_SILU_F16: KernelMeta = meta_of::<DenseGemvW4a16G32GSiluF16>();
// `owl_gemv_w4a16_g32_g_silu_wpr_f16` —— 同上 **+ WPR k 切分 + x 直读**（2026-12-12）
///
/// 抄作对象 = `repos/Strata/engine/src/q4lite/q4_gemv.cu:16 k_s8_split`（WPR 部分）
/// 与 `q4_gemv.cu:34`（x 不进 shared）：WPR 个 warp 共担一行沿 K 切、
/// 部分和按 sub 升序经 smem 合并；签名与 `_g_silu_f16` **逐字相同** ⇒ driver 只换名字。
pub struct DenseGemvW4a16G32GSiluWprF16;

#[kernel_tags("dom.elem", "role.gemv", "phase.decode", "quant.w4a16", "quant.awq")]
impl KernelSpec for DenseGemvW4a16G32GSiluWprF16 {
    const ENTRY: &'static str = "owl_gemv_w4a16_g32_g_silu_wpr_f16";
    const SRC: &'static str = "cu/elems/dense_gemv_w4a16_g32.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("w", Dtype::U32, 2),
        Param::t_in("s", Dtype::F16, 2),
        Param::t_in("z", Dtype::U32, 2),
        Param::t_in("x", Dtype::F16, 2),
        Param::i32("rows"),
        Param::i32("cols"),
        Param::f32("escale"),
        Param::t_out("y", Dtype::F16, 2),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static DENSE_GEMV_W4A16_G32_G_SILU_WPR_F16: KernelMeta =
    meta_of::<DenseGemvW4a16G32GSiluWprF16>();

/// `owl_gemv_w4a16_g32_gwpr{,_silu}_f16` —— 同上两档的 **显式 wpr 版**
/// （台子 `tests/gemv_w4a16_g32_gwpr_gate.rs` 扫档用；生产选 `..._g_silu_wpr_f16`）。
macro_rules! dense_gemv_g32_gwpr_spec {
    ($name:ident, $entry:literal, $silu:literal) => {
        pub struct $name;
        #[kernel_tags("dom.elem", "role.gemv", "phase.decode", "quant.w4a16", "quant.awq")]
        impl KernelSpec for $name {
            const ENTRY: &'static str = $entry;
            const SRC: &'static str = "cu/elems/dense_gemv_w4a16_g32.cu";
            const PARAMS: &'static [Param] = if $silu {
                &[
                    Param::t_in("w", Dtype::U32, 2),
                    Param::t_in("s", Dtype::F16, 2),
                    Param::t_in("z", Dtype::U32, 2),
                    Param::t_in("x", Dtype::F16, 2),
                    Param::i32("rows"),
                    Param::i32("cols"),
                    Param::i32("wpr"),
                    Param::f32("escale"),
                    Param::t_out("y", Dtype::F16, 2),
                ]
            } else {
                &[
                    Param::t_in("w", Dtype::U32, 2),
                    Param::t_in("s", Dtype::F16, 2),
                    Param::t_in("z", Dtype::U32, 2),
                    Param::t_in("x", Dtype::F16, 2),
                    Param::i32("rows"),
                    Param::i32("cols"),
                    Param::i32("wpr"),
                    Param::t_out("y", Dtype::F16, 2),
                ]
            };
            const LAWS: &'static [Law] = &[Law::OutputFinite];
            const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
            const DETERMINISM: Determinism = Determinism::Deterministic;
        }
    };
}

dense_gemv_g32_gwpr_spec!(
    DenseGemvW4a16G32GwprF16,
    "owl_gemv_w4a16_g32_gwpr_f16",
    false
);
dense_gemv_g32_gwpr_spec!(
    DenseGemvW4a16G32GwprSiluF16,
    "owl_gemv_w4a16_g32_gwpr_silu_f16",
    true
);

pub static DENSE_GEMV_W4A16_G32_GWPR_F16: KernelMeta = meta_of::<DenseGemvW4a16G32GwprF16>();
pub static DENSE_GEMV_W4A16_G32_GWPR_SILU_F16: KernelMeta =
    meta_of::<DenseGemvW4a16G32GwprSiluF16>();
pub static DENSE_GEMM_W4A16_G32_F16: KernelMeta = meta_of::<DenseGemmW4a16G32F16>();

/// `owl_dense_gemm_w4a16_g32_ksplit_f16` —— dense g32 GEMM 的 **K 向切分**档
/// （2026-12-11，小形状 Marlin 替代）。`part[ksplit, n, rows]` F32 部分和；
/// 由 [`DenseGemmW4a16G32KsplitReduceF16`] 按 split 升序求和并写回。
pub struct DenseGemmW4a16G32KsplitF16;

#[kernel_tags("dom.elem", "role.gemm", "phase.decode", "quant.w4a16", "quant.awq")]
impl KernelSpec for DenseGemmW4a16G32KsplitF16 {
    const ENTRY: &'static str = "owl_dense_gemm_w4a16_g32_ksplit_f16";
    const SRC: &'static str = "cu/elems/moe_expert_w4a16_v2.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("xe", Dtype::F16, 2),
        Param::t_in("w", Dtype::U32, 2),
        Param::t_in("s", Dtype::F16, 2),
        Param::t_in("zp", Dtype::U32, 2),
        Param::i32("n"),
        Param::i32("rows"),
        Param::i32("cols"),
        Param::i32("groups"),
        Param::i32("ksplit"),
        Param::t_out("part", Dtype::F32, 3),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static DENSE_GEMM_W4A16_G32_KSPLIT_F16: KernelMeta = meta_of::<DenseGemmW4a16G32KsplitF16>();

/// split-K 部分和归约；`mode=1` 时挂 HC down 的 scale·silu（三次 f16 舍入）。
pub struct DenseGemmW4a16G32KsplitReduceF16;

#[kernel_tags("dom.elem", "role.elem", "phase.decode", "quant.w4a16", "quant.awq")]
impl KernelSpec for DenseGemmW4a16G32KsplitReduceF16 {
    const ENTRY: &'static str = "owl_dense_gemm_w4a16_g32_ksplit_reduce_f16";
    const SRC: &'static str = "cu/elems/moe_expert_w4a16_v2.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("part", Dtype::F32, 3),
        Param::i32("n"),
        Param::i32("rows"),
        Param::i32("ksplit"),
        Param::i32("mode"),
        Param::f32("escale"),
        Param::t_out("y", Dtype::F16, 2),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static DENSE_GEMM_W4A16_G32_KSPLIT_REDUCE_F16: KernelMeta =
    meta_of::<DenseGemmW4a16G32KsplitReduceF16>();

/// `owl_dense_gemm_w4a16_g32_add_shared_f16` —— **dense g32 GEMM + add_shared_gated
/// epilogue**（F2b，2026-12-10；MoE shared-down 专用）。
///
/// 语义 = `dense_gemm → cast_16(f16) → add_shared_gated` 旧链的**逐位**复现：
/// 写回点按 `y = f16(routed + f16( f16(acc) / (1+exp(-f16(sg))) ))` 三次 f16
/// 舍入（见 `.cu` 的 `gud_epi`）。除 epilogue 外与
/// [`DenseGemmW4a16G32F16`] **同一份 tile body**、同几何。
/// 多余入参：`routed`（[n, rows] f16）、`sg`（[n, sg_stride] f32 的 `sg_col` 列）。
pub struct DenseGemmW4a16G32AddSharedF16;

#[kernel_tags("dom.elem", "role.gemm", "phase.decode", "quant.w4a16", "quant.awq")]
impl KernelSpec for DenseGemmW4a16G32AddSharedF16 {
    const ENTRY: &'static str = "owl_dense_gemm_w4a16_g32_add_shared_f16";
    const SRC: &'static str = "cu/elems/moe_expert_w4a16_v2.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("xe", Dtype::F16, 2),
        Param::t_in("w", Dtype::U32, 2),
        Param::t_in("s", Dtype::F16, 2),
        Param::t_in("zp", Dtype::U32, 2),
        Param::i32("n"),
        Param::i32("rows"),
        Param::i32("cols"),
        Param::i32("groups"),
        Param::t_in("routed", Dtype::F16, 2),
        // 可以是连续 `[T,1]`，也可以是 `[T,E+1]` 的末列（路线合流档）。
        Param::t_in("sg", Dtype::F32, 2),
        Param::i32("sg_stride"),
        Param::i32("sg_col"),
        Param::t_out("ye", Dtype::F16, 2),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static DENSE_GEMM_W4A16_G32_ADD_SHARED_F16: KernelMeta =
    meta_of::<DenseGemmW4a16G32AddSharedF16>();
pub struct DenseGemmW4a16G32AddSharedRevF16;

#[kernel_tags("dom.elem", "role.gemm", "phase.decode", "quant.w4a16", "quant.awq")]
impl KernelSpec for DenseGemmW4a16G32AddSharedRevF16 {
    const ENTRY: &'static str = "owl_dense_gemm_w4a16_g32_add_shared_rev_f16";
    const SRC: &'static str = "cu/elems/moe_expert_w4a16_v2.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("routed", Dtype::F16, 2),
        Param::t_in("xe", Dtype::F16, 2),
        Param::t_in("w", Dtype::U32, 2),
        Param::t_in("s", Dtype::F16, 2),
        Param::t_in("zp", Dtype::U32, 2),
        Param::i32("n"),
        Param::i32("rows"),
        Param::i32("cols"),
        Param::i32("groups"),
        Param::t_in("sg", Dtype::F32, 2),
        Param::i32("sg_stride"),
        Param::i32("sg_col"),
        Param::t_out("ye", Dtype::F16, 2),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}
pub static DENSE_GEMM_W4A16_G32_ADD_SHARED_REV_F16: KernelMeta =
    meta_of::<DenseGemmW4a16G32AddSharedRevF16>();

/// `owl_dense_gemm_w4a16_g32_add_shared_silu_f16` —— **A 现算 silu** 的
/// dense g32 GEMM + add_shared_gated（2026-12-15；MoE shared-down 专用）。
///
/// 与 [`DenseGemmW4a16G32AddSharedF16`] **同一 tile body / 同一 epilogue**；
/// 差别只在 A 的取法：`xe` = shared gate_up 的**打包输出** [n, 2*cols]
/// （gate 半区在前、up 半区在后），staging 里现算 `f16(silu(g)*u)`，
/// 与 `owl_silu_and_mul_merged_f16` 逐式同源（同一个 `expf` / 单次 f16 舍入）
/// ⇒ 结果与「silu_and_mul_merged → add_shared」旧链**逐位相同**，但少一发。
pub struct DenseGemmW4a16G32AddSharedSiluF16;

#[kernel_tags("dom.elem", "role.gemm", "phase.decode", "quant.w4a16", "quant.awq")]
impl KernelSpec for DenseGemmW4a16G32AddSharedSiluF16 {
    const ENTRY: &'static str = "owl_dense_gemm_w4a16_g32_add_shared_silu_f16";
    const SRC: &'static str = "cu/elems/moe_expert_w4a16_v2.cu";
    const PARAMS: &'static [Param] = &[
        // [n, 2*cols]：gate 半区 [0,cols)、up 半区 [cols,2*cols)
        Param::t_in("xe", Dtype::F16, 2),
        Param::t_in("w", Dtype::U32, 2),
        Param::t_in("s", Dtype::F16, 2),
        Param::t_in("zp", Dtype::U32, 2),
        Param::i32("n"),
        Param::i32("rows"),
        Param::i32("cols"),
        Param::i32("groups"),
        Param::t_in("routed", Dtype::F16, 2),
        Param::t_in("sg", Dtype::F32, 2),
        Param::i32("sg_stride"),
        Param::i32("sg_col"),
        Param::t_out("ye", Dtype::F16, 2),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static DENSE_GEMM_W4A16_G32_ADD_SHARED_SILU_F16: KernelMeta =
    meta_of::<DenseGemmW4a16G32AddSharedSiluF16>();

/// `owl_moe_expert_gemm_w4a16_map_f16` —— **两波 GEMM** 档（刀 B，2026-12-05）：
/// 与上面的 grouped GEMM 同算术，但取 `bounds[2n]`（每行 [start,end)，槽可不相邻）
/// + `slot_map[n]`（波内行 → 槽号），于是「命中波」不必等 miss 的 copy。
pub struct MoeExpertGemmW4a16MapF16;

#[kernel_tags("dom.elem", "role.gemm", "phase.prefill", "quant.w4a16", "quant.awq")]
impl KernelSpec for MoeExpertGemmW4a16MapF16 {
    const ENTRY: &'static str = "owl_moe_expert_gemm_w4a16_map_f16";
    const SRC: &'static str = "cu/elems/moe_expert_w4a16.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("xe", Dtype::F16, 2),
        Param::t_in("bounds", Dtype::F32, 1),
        Param::t_in("w", Dtype::U8, 2),
        Param::t_in("s", Dtype::BF16, 2),
        Param::t_in("zp", Dtype::U32, 2),
        Param::t_in("slot_map", Dtype::U32, 1),
        Param::i32("n"),
        Param::i32("rows"),
        Param::i32("cols"),
        Param::i32("groups"),
        Param::i32("e"),
        // 收尾行映射（可空语义：调用点总传实块，`scatter=false` 时核内忽略）
        Param::t_in("row_map", Dtype::U32, 1),
        // A 行来源映射（F32 [n]；`gsrc=0` 时不读）—— gather 折进 GEMM
        Param::t_in("src_row", Dtype::F32, 1),
        Param::t_out("ye", Dtype::F16, 2),
        Param::i32("scatter"),
        Param::i32("gsrc"),
    ];
    // **无 `OutputFinite`**:本档按 `bounds` 只写**波内行**,输出块的其余行是
    // 上一位使用者的旧值(两波共用一张 `ye`)—— 全块 finite 检查会把旧值当成
    // 本核产出(误判)。有限性由消费面(combine 前的有效行)保证。
    const LAWS: &'static [Law] = &[];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

/// `owl_moe_expert_gate_up_silu_w4a16_f16` —— gate/up 两个 W4A16 矩阵
/// 在同一 K 循环里解码，A 只搬一次，输出直接是 `silu(gate)⊙up`。
pub struct MoeExpertGateUpSiluW4a16F16;

#[kernel_tags("dom.elem", "role.gemm", "phase.decode", "quant.w4a16", "quant.awq")]
impl KernelSpec for MoeExpertGateUpSiluW4a16F16 {
    const ENTRY: &'static str = "owl_moe_expert_gate_up_silu_w4a16_f16";
    const SRC: &'static str = "cu/elems/moe_expert_gate_up_w4a16.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("xe", Dtype::F16, 2),
        Param::t_in("off", Dtype::F32, 1),
        Param::t_in("wg", Dtype::U8, 2),
        Param::t_in("sg", Dtype::BF16, 2),
        Param::t_in("zg", Dtype::U32, 2),
        Param::t_in("wu", Dtype::U8, 2),
        Param::t_in("su", Dtype::BF16, 2),
        Param::t_in("zu", Dtype::U32, 2),
        Param::i32("n"),
        Param::i32("rows"),
        Param::i32("cols"),
        Param::i32("groups"),
        Param::i32("e"),
        Param::t_out("y", Dtype::F16, 2),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

/// `owl_moe_expert_gate_up_silu_w4a16_v2_f16` —— **gate/up v2**（2026-12-08）：
/// 单级 smem（raw nibble，BK=256 = 每行整 cache line）+ 下一级原始字节进寄存器预取，
/// A 只存 8 行（verify 每专家 ≤ 8 entries）+ scale/zp 进寄存器。
///
/// 与 v1 **逐位同算术**（同一 k 序、同一 f16 舍入），基准见
/// `crates/kernels/tests/moe_expert_gu_bench.rs`：v1 90.7 µs → v2 56.7 µs（T=5、D=34）。
/// 前提：`cols % 256 == 0` 且 `(cols/32) % 8 == 0`（向量化 scale 装载）；否则走 v1。
pub struct MoeExpertGateUpSiluW4a16V2F16;

#[kernel_tags("dom.elem", "role.gemm", "phase.decode", "quant.w4a16", "quant.awq")]
impl KernelSpec for MoeExpertGateUpSiluW4a16V2F16 {
    const ENTRY: &'static str = "owl_moe_expert_gate_up_silu_w4a16_v2_f16";
    const SRC: &'static str = "cu/elems/moe_expert_gate_up_w4a16_v2.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("xe", Dtype::F16, 2),
        Param::t_in("off", Dtype::F32, 1),
        Param::t_in("wg", Dtype::U8, 2),
        Param::t_in("sg", Dtype::BF16, 2),
        Param::t_in("zg", Dtype::U32, 2),
        Param::t_in("wu", Dtype::U8, 2),
        Param::t_in("su", Dtype::BF16, 2),
        Param::t_in("zu", Dtype::U32, 2),
        Param::i32("n"),
        Param::i32("rows"),
        Param::i32("cols"),
        Param::i32("groups"),
        Param::i32("e"),
        Param::t_out("y", Dtype::F16, 2),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static MOE_EXPERT_GATE_UP_SILU_W4A16_V2_F16: KernelMeta =
    meta_of::<MoeExpertGateUpSiluW4a16V2F16>();

/// `owl_moe_expert_gate_up_silu_w4a16_v2_gsrc_f16` —— **同核的 A 行 gather 档**
/// （2026-12-10 F6）。同一份 `gu2_body<1>`（编译期内联）⇒ 与 ① **逐位同**；
/// 只多一个 `src_row`（刀 A 的 gather 折进 GEMM），于是 Qwen4 decode/verify
/// 也能用「gate|up|SiLU 一发」而不是 `gsrc×2 + silu_mul`。
pub struct MoeExpertGateUpSiluW4a16V2GsrcF16;

#[kernel_tags("dom.elem", "role.gemm", "phase.decode", "quant.w4a16", "quant.awq")]
impl KernelSpec for MoeExpertGateUpSiluW4a16V2GsrcF16 {
    const ENTRY: &'static str = "owl_moe_expert_gate_up_silu_w4a16_v2_gsrc_f16";
    const SRC: &'static str = "cu/elems/moe_expert_gate_up_w4a16_v2.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("xe", Dtype::F16, 2),
        Param::t_in("off", Dtype::F32, 1),
        Param::t_in("src_row", Dtype::F32, 1),
        Param::t_in("wg", Dtype::U8, 2),
        Param::t_in("sg", Dtype::BF16, 2),
        Param::t_in("zg", Dtype::U32, 2),
        Param::t_in("wu", Dtype::U8, 2),
        Param::t_in("su", Dtype::BF16, 2),
        Param::t_in("zu", Dtype::U32, 2),
        Param::i32("n"),
        Param::i32("rows"),
        Param::i32("cols"),
        Param::i32("groups"),
        Param::i32("e"),
        Param::t_out("y", Dtype::F16, 2),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static MOE_EXPERT_GATE_UP_SILU_W4A16_V2_GSRC_F16: KernelMeta =
    meta_of::<MoeExpertGateUpSiluW4a16V2GsrcF16>();

pub static MOE_EXPERT_GEMM_W4A16_MAP_F16: KernelMeta = meta_of::<MoeExpertGemmW4a16MapF16>();

/// `owl_moe_expert_gemm_w4a8_f16` —— **MoE grouped expert W4A8 GEMM**
/// （AWQ-INT4 g32 × per-token int8 激活；prefill 形态，2026-12-06）。
///
/// B 侧与 W4A16 **逐字节同布局**（同一 bank，零重排）；A 侧 = `a [n,cols] I8`
/// + `a_s [n] F32`（per-token absmax/127）。算术：每 k32 组一次
///   `mma.m16n8k32.s8.s8.s32` → f32 `+= s[n,g]·i32`（组缩放不能后置）。
pub struct MoeExpertGemmW4a8F16;

#[kernel_tags("dom.elem", "role.gemm", "phase.prefill", "quant.w4a8", "quant.awq")]
impl KernelSpec for MoeExpertGemmW4a8F16 {
    const ENTRY: &'static str = "owl_moe_expert_gemm_w4a8_f16";
    const SRC: &'static str = "cu/elems/moe_expert_w4a8.cu";
    const PARAMS: &'static [Param] = &[
        // A 侧 int8 激活（per-token 量化；见 `owl_moe_quant_i8_row_f16`）
        Param::t_in("xe", Dtype::I8, 2),
        Param::t_in("xs", Dtype::F32, 1),
        Param::t_in("off", Dtype::F32, 1),
        Param::t_in("w", Dtype::U8, 2),
        Param::t_in("s", Dtype::BF16, 2),
        Param::t_in("zp", Dtype::U32, 2),
        Param::i32("n"),
        Param::i32("rows"),
        Param::i32("cols"),
        Param::i32("groups"),
        Param::i32("e"),
        Param::t_in("row_map", Dtype::U32, 1),
        Param::t_in("src_row", Dtype::F32, 1),
        Param::t_out("ye", Dtype::F16, 2),
        Param::i32("scatter"),
        Param::i32("gsrc"),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static MOE_EXPERT_GEMM_W4A8_F16: KernelMeta = meta_of::<MoeExpertGemmW4a8F16>();

/// `owl_moe_expert_gemm_w4a8_v2_f16` —— **W4A8 grouped v2 几何**（2026-12-09）：
/// BN=32 / BK=256（权重每行 128 B = 整 cache line）+ 下一级原始字节进寄存器
/// 预取 + BM=32（每读一遍权重覆盖 32 行；prefill 每专家 ~32 行 ⇒ 单遍）。
/// 与 v1 **逐位一致**（组内 int32 精确累加、按 k32 组升序的 f32 收尾不变），
/// 门 = `moe_expert_w4a8_bench` 的逐位对拍。前提：`cols % 256 == 0`。
pub struct MoeExpertGemmW4A8V2F16;

#[kernel_tags("dom.elem", "role.gemm", "phase.prefill", "quant.w4a8", "quant.awq")]
impl KernelSpec for MoeExpertGemmW4A8V2F16 {
    const ENTRY: &'static str = "owl_moe_expert_gemm_w4a8_v2_f16";
    const SRC: &'static str = "cu/elems/moe_expert_w4a8_v2.cu";
    const PARAMS: &'static [Param] = &[
        // 槽序与 v1 **逐字同序**（同一调用点只换语义算子 id）
        Param::t_in("xe", Dtype::I8, 2),
        Param::t_in("xs", Dtype::F32, 1),
        Param::t_in("off", Dtype::F32, 1),
        Param::t_in("w", Dtype::U8, 2),
        Param::t_in("s", Dtype::BF16, 2),
        Param::t_in("zp", Dtype::U32, 2),
        Param::i32("n"),
        Param::i32("rows"),
        Param::i32("cols"),
        Param::i32("groups"),
        Param::i32("e"),
        Param::t_in("row_map", Dtype::U32, 1),
        Param::t_in("src_row", Dtype::F32, 1),
        Param::t_out("ye", Dtype::F16, 2),
        Param::i32("scatter"),
        Param::i32("gsrc"),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static MOE_EXPERT_GEMM_W4A8_V2_F16: KernelMeta = meta_of::<MoeExpertGemmW4A8V2F16>();

/// `owl_moe_expert_gemm_w4a8_map_f16` —— W4A8 的**两波**档（`bounds`+`slot_map`）。
pub struct MoeExpertGemmW4a8MapF16;

#[kernel_tags("dom.elem", "role.gemm", "phase.prefill", "quant.w4a8", "quant.awq")]
impl KernelSpec for MoeExpertGemmW4a8MapF16 {
    const ENTRY: &'static str = "owl_moe_expert_gemm_w4a8_map_f16";
    const SRC: &'static str = "cu/elems/moe_expert_w4a8_v2.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("xe", Dtype::I8, 2),
        Param::t_in("xs", Dtype::F32, 1),
        Param::t_in("bounds", Dtype::F32, 1),
        Param::t_in("w", Dtype::U8, 2),
        Param::t_in("s", Dtype::BF16, 2),
        Param::t_in("zp", Dtype::U32, 2),
        Param::t_in("slot_map", Dtype::U32, 1),
        Param::i32("n"),
        Param::i32("rows"),
        Param::i32("cols"),
        Param::i32("groups"),
        Param::i32("e"),
        Param::t_in("row_map", Dtype::U32, 1),
        Param::t_in("src_row", Dtype::F32, 1),
        Param::t_out("ye", Dtype::F16, 2),
        Param::i32("scatter"),
        Param::i32("gsrc"),
    ];
    // 同 W4A16 map：按 bounds 只写波内行，输出块其余行是旧值 ⇒ 不做全块 finite。
    const LAWS: &'static [Law] = &[];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static MOE_EXPERT_GEMM_W4A8_MAP_F16: KernelMeta = meta_of::<MoeExpertGemmW4a8MapF16>();

/// `owl_moe_expert_gemm_w4a8_map_kout_f16` —— **k-outer / m 块复用版 map GEMM**
/// （2026-12-20）：B 的一次 k-stage 复用给最多 4 个 m32 块（GROUP=128 行）+
/// LDSM + mt 交错；与旧 map **逐位一致**（同 k32 组升序 f32 累加）。生产
/// prefill 每专家 ~108 行 ⇒ 权重 HBM 读/展开 4×→1×（实测 −23% gate/up）。
/// 前提同旧 map：`cols % 256 == 0`。
pub struct MoeExpertGemmW4A8MapKoutF16;

#[kernel_tags("dom.elem", "role.gemm", "phase.prefill", "quant.w4a8", "quant.awq")]
impl KernelSpec for MoeExpertGemmW4A8MapKoutF16 {
    const ENTRY: &'static str = "owl_moe_expert_gemm_w4a8_map_kout_f16";
    const SRC: &'static str = "cu/elems/moe_expert_w4a8_v2.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("xe", Dtype::I8, 2),
        Param::t_in("xs", Dtype::F32, 1),
        Param::t_in("bounds", Dtype::F32, 1),
        Param::t_in("w", Dtype::U8, 2),
        Param::t_in("s", Dtype::BF16, 2),
        Param::t_in("zp", Dtype::U32, 2),
        Param::t_in("slot_map", Dtype::U32, 1),
        Param::i32("n"),
        Param::i32("rows"),
        Param::i32("cols"),
        Param::i32("groups"),
        Param::i32("e"),
        Param::t_in("row_map", Dtype::U32, 1),
        Param::t_in("src_row", Dtype::F32, 1),
        Param::t_out("ye", Dtype::F16, 2),
        Param::i32("scatter"),
        Param::i32("gsrc"),
    ];
    // 同旧 map：按 bounds 只写波内行，输出块其余行是旧值 ⇒ 不做全块 finite。
    const LAWS: &'static [Law] = &[];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static MOE_EXPERT_GEMM_W4A8_MAP_KOUT_F16: KernelMeta = meta_of::<MoeExpertGemmW4A8MapKoutF16>();

/// `owl_moe_quant_i8_row_f16` —— MoE 激活 per-token int8 量化（**无全局因子**）。
///
/// 与 dense W4A8 的 `owl_quant_int8_row_f16` 同量化式（absmax/127、
/// round-nearest-even + 饱和），只是不需要 marlin 的 int16 归一分母 ⇒ 省掉
/// `mul` 设备标量块（专家侧没有装载期全局因子）。
pub struct MoeQuantI8RowF16;

#[kernel_tags("dom.elem", "role.elem", "quant.w4a8", "phase.prefill")]
impl KernelSpec for MoeQuantI8RowF16 {
    const ENTRY: &'static str = "owl_moe_quant_i8_row_f16";
    const SRC: &'static str = "cu/elems/moe_expert_w4a8.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("x", Dtype::F16, 2),
        Param::i32("rows"),
        Param::i32("cols"),
        Param::t_in("scales", Dtype::F32, 1),
        Param::t_out("q", Dtype::I8, 2),
    ];
    const LAWS: &'static [Law] = &[];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static MOE_QUANT_I8_ROW_F16: KernelMeta = meta_of::<MoeQuantI8RowF16>();

/// `owl_moe_quant_rowmask_u8` —— map 量化的 bounds→mask（单 CTA）。
pub struct MoeQuantRowMaskU8;

#[kernel_tags("dom.elem", "role.elem", "quant.w4a8", "phase.prefill")]
impl KernelSpec for MoeQuantRowMaskU8 {
    const ENTRY: &'static str = "owl_moe_quant_rowmask_u8";
    const SRC: &'static str = "cu/elems/moe_expert_w4a8.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("bounds", Dtype::F32, 1),
        Param::t_in("slot_map", Dtype::U32, 1),
        Param::t_out("mask", Dtype::U8, 1),
        Param::i32("n"),
        Param::i32("slots"),
    ];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static MOE_QUANT_ROW_MASK_U8: KernelMeta = meta_of::<MoeQuantRowMaskU8>();

/// `owl_moe_quant_i8_row_map_f16` —— 只对 mask[row]!=0 的行做逐位同式的行量化。
pub struct MoeQuantI8RowMapF16;

#[kernel_tags("dom.elem", "role.elem", "quant.w4a8", "phase.prefill")]
impl KernelSpec for MoeQuantI8RowMapF16 {
    const ENTRY: &'static str = "owl_moe_quant_i8_row_map_f16";
    const SRC: &'static str = "cu/elems/moe_expert_w4a8.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("x", Dtype::F16, 2),
        Param::i32("rows"),
        Param::i32("cols"),
        Param::t_in("mask", Dtype::U8, 1),
        Param::t_in("scales", Dtype::F32, 1),
        Param::t_out("q", Dtype::I8, 2),
    ];
    const LAWS: &'static [Law] = &[];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static MOE_QUANT_I8_ROW_MAP_F16: KernelMeta = meta_of::<MoeQuantI8RowMapF16>();

/// `owl_moe_wave_split` —— 从 plan（miss 的 (expert,slot) 对）+ 槽偏移，把 K 个槽
/// 拆成互不相交的 **hit / miss 两波**，各给 `slots[n]` + `bounds[2n]`（刀 B）。
pub struct MoeWaveSplit;

#[kernel_tags("dom.elem", "role.elem")]
impl KernelSpec for MoeWaveSplit {
    const ENTRY: &'static str = "owl_moe_wave_split";
    const SRC: &'static str = "cu/elems/moe_expert_w4a16.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("plan", Dtype::U32, 1),
        Param::t_in("plan_count", Dtype::U32, 1),
        Param::t_in("off", Dtype::F32, 1),
        Param::t_out("hit_slots", Dtype::U32, 1),
        Param::t_out("hit_bounds", Dtype::F32, 1),
        Param::t_out("n_hit", Dtype::U32, 1),
        Param::t_out("miss_slots", Dtype::U32, 1),
        Param::t_out("miss_bounds", Dtype::F32, 1),
        Param::t_out("n_miss", Dtype::U32, 1),
        Param::i32("k"),
    ];
    const LAWS: &'static [Law] = &[];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static MOE_WAVE_SPLIT: KernelMeta = meta_of::<MoeWaveSplit>();

pub static MOE_EXPERT_GATE_UP_SILU_W4A16_F16: KernelMeta = meta_of::<MoeExpertGateUpSiluW4a16F16>();

/// `owl_moe_expert_gemv_w4a16_f16` —— AWQ-INT4 expert **GEMV**（decode）。
/// 一 warp 一行、16 B/lane（32 nibble）、g32 scale + int4-packed zp。
pub struct MoeExpertGemvW4a16F16;

#[kernel_tags("dom.elem", "role.gemv", "phase.decode", "quant.w4a16", "quant.awq")]
impl KernelSpec for MoeExpertGemvW4a16F16 {
    const ENTRY: &'static str = "owl_moe_expert_gemv_w4a16_f16";
    const SRC: &'static str = "cu/elems/moe_expert_gemv_w4a16.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("xe", Dtype::F16, 2),
        Param::t_in("off", Dtype::F32, 1),
        Param::t_in("w", Dtype::U8, 2),
        Param::t_in("s", Dtype::BF16, 2),
        Param::t_in("zp", Dtype::U32, 2),
        Param::i32("n"),
        Param::i32("rows"),
        Param::i32("cols"),
        Param::i32("groups"),
        Param::i32("e"),
        Param::i32("qsplit"),
        Param::i32("rpw"),
        Param::t_out("ye", Dtype::F16, 2),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static MOE_EXPERT_GEMV_W4A16_F16: KernelMeta = meta_of::<MoeExpertGemvW4a16F16>();

/// `owl_moe_expert_gemv_w4a16_gsrc_f16` —— decode GEMV 的 A 行映射版
/// （gather 折进：A 行 r 读 `xe[src_row[r]]`；src_row 线格式 = F32 行号）
pub struct MoeExpertGemvW4a16GsrcF16;

#[kernel_tags("dom.elem", "role.gemv", "phase.decode", "quant.w4a16", "quant.awq")]
impl KernelSpec for MoeExpertGemvW4a16GsrcF16 {
    const ENTRY: &'static str = "owl_moe_expert_gemv_w4a16_gsrc_f16";
    const SRC: &'static str = "cu/elems/moe_expert_gemv_w4a16.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("xe", Dtype::F16, 2),
        Param::t_in("off", Dtype::F32, 1),
        Param::t_in("src_row", Dtype::F32, 1),
        Param::t_in("w", Dtype::U8, 2),
        Param::t_in("s", Dtype::BF16, 2),
        Param::t_in("zp", Dtype::U32, 2),
        Param::i32("n"),
        Param::i32("rows"),
        Param::i32("cols"),
        Param::i32("groups"),
        Param::i32("e"),
        Param::i32("qsplit"),
        Param::i32("rpw"),
        Param::t_out("ye", Dtype::F16, 2),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static MOE_EXPERT_GEMV_W4A16_GSRC_F16: KernelMeta = meta_of::<MoeExpertGemvW4a16GsrcF16>();

/// `owl_moe_expert_gemv_w4a16_gsrc_gu_silu_f16` —— decode T=1 的
/// gate|up|SiLU 单发 GEMV（同一 warp 行算 gate+up，逐位同 gsrc×2+silu_mul）。
pub struct MoeExpertGemvW4a16GsrcGuSiluF16;

#[kernel_tags("dom.elem", "role.gemv", "phase.decode", "quant.w4a16", "quant.awq")]
impl KernelSpec for MoeExpertGemvW4a16GsrcGuSiluF16 {
    const ENTRY: &'static str = "owl_moe_expert_gemv_w4a16_gsrc_gu_silu_f16";
    const SRC: &'static str = "cu/elems/moe_expert_gemv_w4a16.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("xe", Dtype::F16, 2),
        Param::t_in("off", Dtype::F32, 1),
        Param::t_in("src_row", Dtype::F32, 1),
        Param::t_in("wg", Dtype::U8, 2),
        Param::t_in("sg", Dtype::BF16, 2),
        Param::t_in("zg", Dtype::U32, 2),
        Param::t_in("wu", Dtype::U8, 2),
        Param::t_in("su", Dtype::BF16, 2),
        Param::t_in("zu", Dtype::U32, 2),
        Param::i32("n"),
        Param::i32("rows"),
        Param::i32("cols"),
        Param::i32("groups"),
        Param::i32("e"),
        Param::i32("rpw"),
        Param::t_out("ye", Dtype::F16, 2),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static MOE_EXPERT_GEMV_W4A16_GSRC_GU_SILU_F16: KernelMeta =
    meta_of::<MoeExpertGemvW4a16GsrcGuSiluF16>();

/// `owl_moe_expert_gemv_w4a16_f16scale_f16` —— 同 GEMV，scale 走 **F16**
/// （dense g32 bank）。
pub struct MoeExpertGemvW4a16F16Scale;

#[kernel_tags("dom.elem", "role.gemv", "phase.decode", "phase.verify")]
impl KernelSpec for MoeExpertGemvW4a16F16Scale {
    const ENTRY: &'static str = "owl_moe_expert_gemv_w4a16_f16scale_f16";
    const SRC: &'static str = "cu/elems/moe_expert_gemv_w4a16_f16scale.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("xe", Dtype::F16, 2),
        Param::t_in("off", Dtype::F32, 1),
        Param::t_in("w", Dtype::U32, 2),
        Param::t_in("s", Dtype::F16, 2),
        Param::t_in("zp", Dtype::U32, 2),
        Param::i32("n"),
        Param::i32("rows"),
        Param::i32("cols"),
        Param::i32("groups"),
        Param::i32("e"),
        Param::i32("qsplit"),
        Param::i32("rpw"),
        Param::t_out("ye", Dtype::F16, 2),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static MOE_EXPERT_GEMV_W4A16_F16SCALE: KernelMeta = meta_of::<MoeExpertGemvW4a16F16Scale>();

/// `owl_hc_down_gemv_w4a16_f16scale_f16` —— 单 expert、无 off 的 f16-scale GEMV。
pub struct HcDownGemvW4a16F16Scale;

#[kernel_tags("dom.elem", "role.gemv", "phase.decode", "phase.verify")]
impl KernelSpec for HcDownGemvW4a16F16Scale {
    const ENTRY: &'static str = "owl_hc_down_gemv_w4a16_f16scale_f16";
    const SRC: &'static str = "cu/elems/hc_down_gemv_w4a16_f16scale.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("xe", Dtype::F16, 2),
        Param::t_in("w", Dtype::U32, 2),
        Param::t_in("s", Dtype::F16, 2),
        Param::t_in("zp", Dtype::U32, 2),
        Param::i32("n"),
        Param::i32("rows"),
        Param::i32("cols"),
        Param::i32("groups"),
        Param::i32("qsplit"),
        Param::i32("rpw"),
        Param::t_out("ye", Dtype::F16, 2),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static HC_DOWN_GEMV_W4A16_F16SCALE: KernelMeta = meta_of::<HcDownGemvW4a16F16Scale>();
// `owl_moe_front_f32` —— **MoE 前奏三合一**（2026-12-13 W16）：
/// route + offsets + dispatch 一发（**只接 t == 1**）。
///
/// 单输出 `[2K | E+1 | 3K]` f32：权重 ‖ 下标 ‖ off ‖ disp。
/// 只接 decode 的物理原因见 `.cu` 头注（route 核是 grid=(T,1)，一 token 一
/// CTA ⇒ 顺手写的直方图在多 token 下不是全局的；本核单 CTA 串行做完整前奏）。
/// 约束：`E <= 1024`、`1 <= K <= 32`、block = 256、t = 1。
pub struct MoeFrontF32;

#[kernel_tags("dom.elem", "role.elem", "phase.decode")]
impl KernelSpec for MoeFrontF32 {
    const ENTRY: &'static str = "owl_moe_front_f32";
    const SRC: &'static str = "cu/elems/moe_front.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("logits", Dtype::F32, 2),
        // 单缓冲四段：weights [K] ‖ ids [K] ‖ off [E+1] ‖ disp [3K]
        Param::t_out("out", Dtype::F32, 1),
        Param::i32("e"),
        Param::i32("lstride"),
        Param::i32("k"),
        Param::i32("norm_topk"),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static MOE_FRONT_F32: KernelMeta = meta_of::<MoeFrontF32>();
// `owl_moe_router_f32` —— **MoE router**：softmax → stable top-k → renormalize。
///
/// 输入 = 已算好的 logits `[T,E]` f32（gate GEMM 由 `owl_matmul_nt_f32` 等
/// 负责）；单输出 `[T,2K]` f32（`[0,K)` 权重、`[K,2K)` experts 整数下标）。
/// stable 语义：同值取小索引（与 `torch.topk` 对拍口径，见 `.cu` 头注）。
/// 约束：`E <= 1024`、`1 <= K <= 32`、block = 256。
pub struct MoeRouterF32;

#[kernel_tags("dom.elem", "role.elem", "phase.prefill", "phase.decode")]
impl KernelSpec for MoeRouterF32 {
    const ENTRY: &'static str = "owl_moe_router_f32";
    const SRC: &'static str = "cu/elems/moe_router.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("logits", Dtype::F32, 2),
        // use_scratch=1 时：全局 cnt[E] | ticket[E]（常驻自清；T>1 的 off 用）
        Param::t_in("scratch", Dtype::F32, 0),
        // 单缓冲三段：weights [slots] ‖ ids [slots] ‖ off [E+1]（O 槽末位）
        Param::t_out("out", Dtype::F32, 1),
        Param::i32("t"),
        Param::i32("e"),
        Param::i32("lstride"),
        Param::i32("k"),
        Param::i32("norm_topk"),
        // 0=旧路写 off；1=全局 scratch 写 off；2=**跳过 off（只产 weights/ids）**
        Param::i32("use_scratch"),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static MOE_ROUTER_F32: KernelMeta = meta_of::<MoeRouterF32>();
/// `owl_moe_route_plan_f32` —— 控制面单发：router top-k + off + 铺平（2026-12-13）。
/// O 槽 = off（末位）；weights/ids/disp/inv 按 t_inout 由调用方给块；
/// scratch = 每次调用的 zeros [E+1]（cnt | ticket）。
pub struct MoeRoutePlanF32;

#[kernel_tags("dom.elem", "role.elem", "phase.decode")]
impl KernelSpec for MoeRoutePlanF32 {
    const ENTRY: &'static str = "owl_moe_route_plan_f32";
    const SRC: &'static str = "cu/elems/moe_route_plan.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("logits", Dtype::F32, 2),
        Param::t_inout("weights", Dtype::F32, 1),
        Param::t_inout("ids", Dtype::F32, 1),
        Param::t_inout("disp", Dtype::F32, 1),
        Param::t_inout("inv", Dtype::U32, 1),
        Param::t_in("scratch", Dtype::F32, 0),
        Param::t_out("off", Dtype::F32, 1),
        Param::i32("t"),
        Param::i32("e"),
        Param::i32("lstride"),
        Param::i32("k"),
        Param::i32("norm_topk"),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

/// `owl_cast_f32_u32` —— f32 → u32（整数前缀和转 int32 边界表用）。
pub struct CastF32U32;
#[kernel_tags("dom.elem", "role.elem", "phase.decode", "phase.prefill")]
impl KernelSpec for CastF32U32 {
    const ENTRY: &'static str = "owl_cast_f32_u32";
    const SRC: &'static str = "cu/elems/cast.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("x", Dtype::F32, 1),
        Param::i32("n"),
        Param::t_out("out", Dtype::U32, 1),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}
pub static CAST_F32_U32: KernelMeta = meta_of::<CastF32U32>();

/// `owl_arange_u32` —— 0..n-1 恒等表（专家 MMA 的 `ids_dst`）。
pub struct ArangeU32;
#[kernel_tags("dom.elem", "role.elem", "phase.prefill")]
impl KernelSpec for ArangeU32 {
    const ENTRY: &'static str = "owl_arange_u32";
    const SRC: &'static str = "cu/elems/cast.cu";
    const PARAMS: &'static [Param] = &[Param::t_out("out", Dtype::U32, 1), Param::i32("n")];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}
pub static ARANGE_U32: KernelMeta = meta_of::<ArangeU32>();

pub static MOE_ROUTE_PLAN_F32: KernelMeta = meta_of::<MoeRoutePlanF32>();

/// `owl_moe_router_sg_f32` —— **MoE router + shared-gate 合流**（2026-12-10）。
///
/// 只接 decode/verify 档（`m ≤ 8`）：一发写出 `[m, e+1]`，前 e 列是 router
/// logits、末列是 shared-gate logit。每列走 `owl_matmul_nt_f32` 的 m≤8 分支
/// **同一份**归约（逐字节等价），门 = models `router_sg_logits_matches_two_calls`。
pub struct RouterSgLogitsF32;

#[kernel_tags("dom.elem", "role.gemv", "phase.decode", "phase.verify")]
impl KernelSpec for RouterSgLogitsF32 {
    const ENTRY: &'static str = "owl_moe_router_sg_f32";
    const SRC: &'static str = "cu/elems/router_matmul.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("a", Dtype::F32, 2),
        Param::t_in("w_router", Dtype::F32, 2),
        Param::t_in("w_sg", Dtype::F32, 2),
        Param::t_out("out", Dtype::F32, 2),
        Param::i32("m"),
        Param::i32("k"),
        Param::i32("e"),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static ROUTER_SG_LOGITS_F32: KernelMeta = meta_of::<RouterSgLogitsF32>();
/// `owl_moe_router_sg_f16` —— 同上，**f16 激活**版（省掉 `cast_f16_f32` 一发；
/// 与 f32 版逐位等价，因为 f16→f32 是精确提升）。
pub struct RouterSgLogitsF16;

#[kernel_tags("dom.elem", "role.gemv", "phase.decode", "phase.verify")]
impl KernelSpec for RouterSgLogitsF16 {
    const ENTRY: &'static str = "owl_moe_router_sg_f16";
    const SRC: &'static str = "cu/elems/router_matmul.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("a", Dtype::F16, 2),
        Param::t_in("w_router", Dtype::F32, 2),
        Param::t_in("w_sg", Dtype::F32, 2),
        Param::t_out("out", Dtype::F32, 2),
        Param::i32("m"),
        Param::i32("k"),
        Param::i32("e"),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static ROUTER_SG_LOGITS_F16: KernelMeta = meta_of::<RouterSgLogitsF16>();

/// `owl_moe_offsets_f32` —— 每 expert 槽数 + 前缀和（`off[E+1]`）。
/// 计数用 shared 原子（只影响计数不影响顺序），前缀和由 thread 0 串行建，
/// ⇒ 确定性。`off[E] == n` ⇔ 所有 id 都在 `[0,E)`。
/// `skip >= 0` = 调用方声明的哨兵值（不计数、不告警；paged 多波的「非本波」）。
pub struct MoeOffsetsF32;

#[kernel_tags("dom.elem", "role.elem", "phase.prefill", "phase.decode")]
impl KernelSpec for MoeOffsetsF32 {
    const ENTRY: &'static str = "owl_moe_offsets_f32";
    const SRC: &'static str = "cu/elems/moe_dispatch.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("ids", Dtype::F32, 1),
        Param::t_out("off", Dtype::F32, 1),
        Param::i32("n"),
        Param::i32("e"),
        Param::i32("skip"),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static MOE_OFFSETS_F32: KernelMeta = meta_of::<MoeOffsetsF32>();

/// `owl_moe_dispatch_f32` —— expert 主序铺平（块级 stream compaction，
/// 槽号升序 ⇒ 确定性）。输出单缓冲 `[3n]`：`token | weight | pos_of_slot`。
pub struct MoeDispatchF32;

#[kernel_tags("dom.elem", "role.elem", "phase.prefill", "phase.decode")]
impl KernelSpec for MoeDispatchF32 {
    const ENTRY: &'static str = "owl_moe_dispatch_f32";
    const SRC: &'static str = "cu/elems/moe_dispatch.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("ids", Dtype::F32, 1),
        Param::t_in("weights", Dtype::F32, 1),
        Param::t_in("off", Dtype::F32, 1),
        Param::t_out("out", Dtype::F32, 1),
        // 铺平位置 → entry（刀 A：down-GEMM 收尾散射，省掉 unpermute 一发）
        Param::t_inout("inv", Dtype::U32, 1),
        Param::i32("n"),
        Param::i32("e"),
        Param::i32("k"),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

/// `owl_moe_dispatch_off_f32` —— 单 CTA 融合：直方图+前缀（off）+铺平（out/inv）一发。
/// off 是节点真输出（O 槽末位）；out/inv 由调用方给块（t_inout）。
pub struct MoeDispatchOffF32;

#[kernel_tags("dom.elem", "role.elem", "phase.prefill", "phase.decode")]
impl KernelSpec for MoeDispatchOffF32 {
    const ENTRY: &'static str = "owl_moe_dispatch_off_f32";
    const SRC: &'static str = "cu/elems/moe_dispatch.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("ids", Dtype::F32, 1),
        Param::t_in("weights", Dtype::F32, 1),
        Param::t_inout("out", Dtype::F32, 1),
        Param::t_inout("inv", Dtype::U32, 1),
        Param::t_out("off", Dtype::F32, 1),
        Param::i32("n"),
        Param::i32("e"),
        Param::i32("k"),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static MOE_DISPATCH_OFF_F32: KernelMeta = meta_of::<MoeDispatchOffF32>();
/// `owl_moe_rank_plan_f32` —— rank 版 off+perm（全并行，避开单 CTA 串行前缀）。
pub struct MoeRankPlanF32;

#[kernel_tags("dom.elem", "role.elem", "phase.decode")]
impl KernelSpec for MoeRankPlanF32 {
    const ENTRY: &'static str = "owl_moe_rank_plan_f32";
    const SRC: &'static str = "cu/elems/moe_dispatch.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("ids", Dtype::F32, 1),
        Param::t_in("weights", Dtype::F32, 1),
        Param::t_inout("disp", Dtype::F32, 1),
        Param::t_inout("inv", Dtype::U32, 1),
        Param::t_inout("route", Dtype::F32, 1),
        Param::t_out("off", Dtype::F32, 1),
        Param::i32("n"),
        Param::i32("e"),
        Param::i32("k"),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static MOE_RANK_PLAN_F32: KernelMeta = meta_of::<MoeRankPlanF32>();

/// `owl_moe_localize_f32` —— **专家窗口本地化**（EP）：全局 route 平面 → 本地。
///
/// 越窗条目写 `(w=0, id=0)`：下游 `offsets`/`dispatch`/`rank_plan` 的
/// 「id ∈ [0,n)」前提原样成立，不需要每核加「跳过」分支；权重 0 ⇒ 在 combine
/// 里精确抵消。
pub struct MoeLocalizeF32;

#[kernel_tags("dom.elem", "role.elem", "phase.decode")]
impl KernelSpec for MoeLocalizeF32 {
    const ENTRY: &'static str = "owl_moe_localize_f32";
    const SRC: &'static str = "cu/elems/moe_dispatch.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("weights", Dtype::F32, 1),
        Param::t_in("ids", Dtype::F32, 1),
        Param::t_out("out", Dtype::F32, 1),
        Param::i32("n"),
        Param::i32("base"),
        Param::i32("count"),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static MOE_LOCALIZE_F32: KernelMeta = meta_of::<MoeLocalizeF32>();
pub static MOE_DISPATCH_F32: KernelMeta = meta_of::<MoeDispatchF32>();

/// `owl_moe_combine_f32` —— 按 slot 固定序收回（无 atomicAdd ⇒ 可复现）。
pub struct MoeCombineF32;

#[kernel_tags("dom.elem", "role.elem", "phase.prefill", "phase.decode")]
impl KernelSpec for MoeCombineF32 {
    const ENTRY: &'static str = "owl_moe_combine_f32";
    const SRC: &'static str = "cu/elems/moe_dispatch.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("ye", Dtype::F32, 2),
        Param::t_in("disp", Dtype::F32, 1),
        Param::t_out("y", Dtype::F32, 2),
        Param::i32("t"),
        Param::i32("k"),
        Param::i32("h"),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static MOE_COMBINE_F32: KernelMeta = meta_of::<MoeCombineF32>();

/// `owl_moe_combine_f16` —— 生产臂：expert 输出是 f16，累加仍在 f32。
/// 布局与 `owl_moe_combine_f32` 逐字同律（disp 恒 f32：token/weight/pos）。
pub struct MoeCombineF16;
#[kernel_tags("dom.elem", "role.elem", "phase.prefill", "phase.decode")]
impl KernelSpec for MoeCombineF16 {
    const ENTRY: &'static str = "owl_moe_combine_f16";
    const SRC: &'static str = "cu/elems/moe_dispatch.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("ye", Dtype::F16, 2),
        Param::t_in("disp", Dtype::F32, 1),
        Param::t_out("y", Dtype::F16, 2),
        Param::i32("t"),
        Param::i32("k"),
        Param::i32("h"),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static MOE_COMBINE_F16: KernelMeta = meta_of::<MoeCombineF16>();

// ============================================================================
// Paged Experts（2026-12-05；host store → K 槽 → 设备端 LRU/波次）
// ============================================================================

/// `owl_moe_paged_plan_f32` —— 设备端落户（单波 LRU / 多波 rank 分波）。
/// 单 block、thread 0 串行写状态（确定性）；E ≤ 1024、K ≤ 1024。
pub struct MoePagedPlanF32;

#[kernel_tags("dom.elem", "role.elem", "phase.prefill", "phase.decode")]
impl KernelSpec for MoePagedPlanF32 {
    const ENTRY: &'static str = "owl_moe_paged_plan_f32";
    const SRC: &'static str = "cu/elems/moe_paged.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("ids", Dtype::F32, 1),
        Param::t_inout("res_slot", Dtype::U32, 1),
        Param::t_inout("res_expert", Dtype::U32, 1),
        Param::t_inout("lastuse", Dtype::U32, 1),
        Param::t_inout("step", Dtype::U32, 1),
        Param::t_inout("waves", Dtype::U32, 1),
        Param::t_inout("step_slot", Dtype::U32, 1),
        Param::t_inout("plan", Dtype::U32, 1),
        Param::t_out("plan_count", Dtype::U32, 1),
        Param::t_inout("hits", Dtype::U32, 1),
        // [E] 本步需搬页（1）/ 驻留命中（0）—— 多波档的 copy 只看它（刀 B 第二步）
        Param::t_inout("page", Dtype::U32, 1),
        // [16] P0 诊断：miss 专家行数分布（host-mapped，GPU 写 host 读，无 dtoh）
        Param::t_out("stat", Dtype::U32, 1),
        Param::i32("n"),
        Param::i32("e"),
        Param::i32("k"),
        Param::i32("policy"),
        // CPU 桥容量（0 = 无桥 ⇒ miss 走 PCIe 搬页；>0 且 n 装得下 ⇒ 静态档不搬页）
        Param::i32("bridge_entries"),
        // 有桥时 miss 的 PCIe 车道份额（0..256 = `[store.moe] pcie_frac × 256`）
        Param::i32("pcie_num"),
        // 桥的 top_k（直方图判据：n > top_k ⇔ verify 窗口；注意 k 是槽数）
        Param::i32("bridge_topk"),
    ];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static MOE_PAGED_PLAN_F32: KernelMeta = meta_of::<MoePagedPlanF32>();

/// `owl_moe_wait_flag_u32` —— graph 内等待 host-mapped U32 flag（CPU 协同）。
pub struct MoeWaitFlagU32;

#[kernel_tags("dom.elem", "role.elem", "phase.decode")]
impl KernelSpec for MoeWaitFlagU32 {
    const ENTRY: &'static str = "owl_moe_wait_flag_u32";
    const SRC: &'static str = "cu/elems/moe_paged.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("flag", Dtype::U32, 1),
        Param::i32("target"),
        Param::i32("max_spins"),
        Param::t_out("done", Dtype::U32, 1),
    ];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static MOE_WAIT_FLAG_U32: KernelMeta = meta_of::<MoeWaitFlagU32>();

/// `owl_moe_cpu_publish_f32` —— graph 内发布 CPU-miss 请求。
/// 输出 masked route（设备）+ host expert/row/weight/x；最后递增 host req。
pub struct MoeCpuPublish;

#[kernel_tags("dom.elem", "role.elem", "phase.decode")]
impl KernelSpec for MoeCpuPublish {
    const ENTRY: &'static str = "owl_moe_cpu_publish_f32";
    const SRC: &'static str = "cu/elems/moe_paged.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("ids", Dtype::F32, 1),
        Param::t_in("weights", Dtype::F32, 1),
        Param::t_in("page", Dtype::U32, 1),
        Param::t_in("res_slot", Dtype::U32, 1),
        Param::t_in("res_expert", Dtype::U32, 1),
        Param::i32("slots"),
        Param::t_in("dep", Dtype::U32, 1),
        Param::t_in("x", Dtype::F16, 2),
        Param::t_out("masked", Dtype::F32, 1),
        Param::t_inout("h_expert", Dtype::U32, 1),
        Param::t_inout("h_row", Dtype::U32, 1),
        Param::t_inout("h_weight", Dtype::F32, 1),
        Param::t_inout("h_x", Dtype::F32, 2),
        Param::t_inout("h_n", Dtype::U32, 1),
        Param::t_inout("h_req", Dtype::U32, 1),
        Param::i32("n"),
        Param::i32("k"),
        Param::i32("t"),
        Param::i32("h"),
        Param::i32("gpu_experts"),
        Param::i32("experts"),
        Param::i32("max_cpu"),
        Param::i32("static_mask"),
        Param::t_inout("d_row", Dtype::U32, 1),
        Param::t_inout("d_weight", Dtype::F32, 1),
    ];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static MOE_CPU_PUBLISH: KernelMeta = meta_of::<MoeCpuPublish>();

/// `owl_moe_paged_bridge_front_f32` —— 静态热集 + CPU 桥 + pcie_num==0 + 单波的
/// **plan + cpu_publish + slot_ids 三合一前端**（2026-12-22）。
/// 输出：masked route、slot_ids 单波输出（out_ids/out_w/off）、host 账、设备
/// row/weight 镜像；唯一系统 fence 后 `h_req++`。
pub struct MoePagedBridgeFrontF32;

#[kernel_tags("dom.elem", "role.elem", "phase.decode")]
impl KernelSpec for MoePagedBridgeFrontF32 {
    const ENTRY: &'static str = "owl_moe_paged_bridge_front_f32";
    const SRC: &'static str = "cu/elems/moe_paged.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("ids", Dtype::F32, 1),
        Param::t_in("weights", Dtype::F32, 1),
        Param::t_inout("res_slot", Dtype::U32, 1),
        Param::t_in("res_expert", Dtype::U32, 1),
        Param::t_inout("lastuse", Dtype::U32, 1),
        Param::t_inout("step", Dtype::U32, 1),
        Param::t_inout("waves", Dtype::U32, 1),
        Param::t_inout("step_slot", Dtype::U32, 1),
        Param::t_inout("plan_count", Dtype::U32, 1),
        Param::t_inout("page", Dtype::U32, 1),
        Param::t_inout("stat", Dtype::U32, 1),
        Param::t_in("x", Dtype::F16, 2),
        Param::t_inout("masked", Dtype::F32, 1),
        Param::t_out("out_ids", Dtype::F32, 1),
        Param::t_inout("out_w", Dtype::F32, 1),
        Param::t_inout("off", Dtype::F32, 1),
        Param::t_inout("h_expert", Dtype::U32, 1),
        Param::t_inout("h_row", Dtype::U32, 1),
        Param::t_inout("h_weight", Dtype::F32, 1),
        Param::t_inout("h_x", Dtype::F32, 2),
        Param::t_inout("h_n", Dtype::U32, 1),
        Param::t_inout("h_req", Dtype::U32, 1),
        Param::t_inout("d_row", Dtype::U32, 1),
        Param::t_inout("d_weight", Dtype::F32, 1),
        Param::i32("n"),
        Param::i32("e"),
        Param::i32("slots"),
        Param::i32("topk"),
        Param::i32("t"),
        Param::i32("h"),
    ];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static MOE_PAGED_BRIDGE_FRONT_F32: KernelMeta = meta_of::<MoePagedBridgeFrontF32>();

/// `owl_moe_cpu_wait_u32` —— graph 内等 host-mapped `done >= req`。
/// `dep` 只建立执行边（hit GEMM 之后再等），不读。
pub struct MoeCpuWaitU32;

#[kernel_tags("dom.elem", "role.elem", "phase.decode")]
impl KernelSpec for MoeCpuWaitU32 {
    const ENTRY: &'static str = "owl_moe_cpu_wait_u32";
    const SRC: &'static str = "cu/elems/moe_paged.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("dep", Dtype::F16, 2),
        Param::t_in("done", Dtype::U32, 1),
        Param::t_in("req", Dtype::U32, 1),
        Param::i32("max_spins"),
        Param::t_out("ok", Dtype::U32, 1),
    ];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static MOE_CPU_WAIT_U32: KernelMeta = meta_of::<MoeCpuWaitU32>();

/// `owl_moe_paged_prefill_publish_f32` —— prefill CPU share：masked route +
/// 共享 host 账（weight/expert）+ 每层 n/req++（单 CTA）。
pub struct MoePagedPrefillPublish;

#[kernel_tags("dom.elem", "role.elem", "phase.prefill")]
impl KernelSpec for MoePagedPrefillPublish {
    const ENTRY: &'static str = "owl_moe_paged_prefill_publish_f32";
    const SRC: &'static str = "cu/elems/moe_paged.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("ids", Dtype::F32, 1),
        Param::t_in("weights", Dtype::F32, 1),
        Param::t_in("cpu_flag", Dtype::U32, 1),
        Param::t_in("dep", Dtype::U32, 1),
        Param::t_out("masked", Dtype::F32, 1),
        Param::t_inout("h_weight", Dtype::F32, 1),
        Param::t_inout("h_expert", Dtype::U32, 1),
        Param::t_inout("h_n", Dtype::U32, 1),
        Param::t_inout("h_req", Dtype::U32, 1),
        Param::i32("n"),
        Param::i32("k"),
        Param::i32("e"),
    ];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static MOE_PAGED_PREFILL_PUBLISH: KernelMeta = meta_of::<MoePagedPrefillPublish>();

/// `owl_moe_paged_select_cpu_f32` —— prefill CPU share 的每层动态挑选：
/// 固定 G 个最重的非驻留专家留 GPU ring，其余（最省的）进 cpu_flag。
pub struct MoePagedSelectCpuF32;

#[kernel_tags("dom.elem", "role.elem", "phase.prefill")]
impl KernelSpec for MoePagedSelectCpuF32 {
    const ENTRY: &'static str = "owl_moe_paged_select_cpu_f32";
    const SRC: &'static str = "cu/elems/moe_paged.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("off", Dtype::F32, 1),
        Param::t_in("res_slot", Dtype::U32, 1),
        Param::t_in("res_expert", Dtype::U32, 1),
        Param::t_inout("cpu_flag", Dtype::U32, 1),
        Param::t_out("stream_list", Dtype::U32, 1),
        Param::i32("e"),
        Param::i32("k"),
        Param::i32("g_gpu"),
    ];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static MOE_PAGED_SELECT_CPU_F32: KernelMeta = meta_of::<MoePagedSelectCpuF32>();

/// `owl_moe_quant_act_i8_row_host_f16` —— prefill CPU share 的 x→QuantAct
/// 量化（per-32 组 scale/group_sum；只写有 CPU entry 的行；写 host-mapped
/// 三件；dep_out 只作依赖锚）。
pub struct MoeQuantActI8RowHostF16;

#[kernel_tags("dom.elem", "role.elem", "phase.prefill")]
impl KernelSpec for MoeQuantActI8RowHostF16 {
    const ENTRY: &'static str = "owl_moe_quant_act_i8_row_host_f16";
    const SRC: &'static str = "cu/elems/moe_paged.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("x", Dtype::F16, 2),
        Param::t_in("ids", Dtype::F32, 1),
        Param::t_in("cpu_flag", Dtype::U32, 1),
        Param::t_inout("xq_x", Dtype::I8, 2),
        Param::t_inout("xq_scale", Dtype::F32, 2),
        Param::t_inout("xq_sum", Dtype::U32, 2),
        Param::t_in("dep", Dtype::U32, 0),
        Param::t_out("dep_out", Dtype::U32, 1),
        Param::i32("t"),
        Param::i32("h"),
        Param::i32("k"),
        Param::i32("e"),
    ];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static MOE_QUANT_ACT_I8_ROW_HOST_F16: KernelMeta = meta_of::<MoeQuantActI8RowHostF16>();

/// `owl_moe_combine_cpu_prefill_f32` —— prefill CPU share 的收割：每 token row
/// 按 top-k 加 `weight*parts[entry]`（只读 CPU entry 的 host-mapped 行）。
pub struct MoeCombineCpuPrefillF32;

#[kernel_tags("dom.elem", "role.elem", "phase.prefill")]
impl KernelSpec for MoeCombineCpuPrefillF32 {
    const ENTRY: &'static str = "owl_moe_combine_cpu_prefill_f32";
    const SRC: &'static str = "cu/elems/moe_paged.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("routed", Dtype::F16, 2),
        Param::t_in("ids", Dtype::F32, 1),
        Param::t_in("weights", Dtype::F32, 1),
        Param::t_in("cpu_flag", Dtype::U32, 1),
        Param::t_in("parts", Dtype::F32, 2),
        Param::t_in("dep", Dtype::U32, 1),
        Param::t_out("out", Dtype::F16, 2),
        Param::i32("t"),
        Param::i32("k"),
        Param::i32("h"),
        Param::i32("e"),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static MOE_COMBINE_CPU_PREFILL_F32: KernelMeta = meta_of::<MoeCombineCpuPrefillF32>();

/// `owl_moe_paged_copy` —— host → 槽（gate/up/down × 权重/scale 六段）。
/// `mode 0` = 单波按 plan miss 表；`mode 1` = 多波搬本波全部 expert。
pub struct MoePagedCopy;

#[kernel_tags("dom.elem", "role.elem", "phase.prefill", "phase.decode")]
impl KernelSpec for MoePagedCopy {
    const ENTRY: &'static str = "owl_moe_paged_copy";
    const SRC: &'static str = "cu/elems/moe_paged.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("plan", Dtype::U32, 1),
        Param::t_in("plan_count", Dtype::U32, 1),
        Param::t_in("waves", Dtype::U32, 1),
        Param::t_in("step_slot", Dtype::U32, 1),
        Param::t_in("page", Dtype::U32, 1),
        Param::t_in("dep", Dtype::F16, 2),
        Param::t_in("hg", Dtype::F8E4M3, 2),
        Param::t_in("hu", Dtype::F8E4M3, 2),
        Param::t_in("hd", Dtype::F8E4M3, 2),
        Param::t_in("hgs", Dtype::F32, 2),
        Param::t_in("hus", Dtype::F32, 2),
        Param::t_in("hds", Dtype::F32, 2),
        Param::t_out("dg", Dtype::F8E4M3, 2),
        Param::t_inout("du", Dtype::F8E4M3, 2),
        Param::t_inout("dd", Dtype::F8E4M3, 2),
        Param::t_inout("dgs", Dtype::F32, 2),
        Param::t_inout("dus", Dtype::F32, 2),
        Param::t_inout("dds", Dtype::F32, 2),
        Param::sz("bg"),
        Param::sz("bu"),
        Param::sz("bd"),
        Param::sz("bgs"),
        Param::sz("bus"),
        Param::sz("bds"),
        Param::i32("e"),
        Param::i32("k"),
        Param::i32("wave"),
        Param::i32("mode"),
    ];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static MOE_PAGED_COPY: KernelMeta = meta_of::<MoePagedCopy>();

/// `owl_moe_paged_copy_awq` —— AWQ-INT4 的 9 段搬页（权/scale/zp × gate/up/down）。
///
/// 与六段核同语义（plan / waves / step_slot 选择、行内 4 段、16B 尾路径）；
/// 段数不同 = 签名不同，不复用。
pub struct MoePagedCopyAwq;

#[kernel_tags(
    "dom.elem",
    "role.elem",
    "phase.prefill",
    "phase.decode",
    "quant.w4a16"
)]
impl KernelSpec for MoePagedCopyAwq {
    const ENTRY: &'static str = "owl_moe_paged_copy_awq";
    const SRC: &'static str = "cu/elems/moe_paged.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("plan", Dtype::U32, 1),
        Param::t_in("plan_count", Dtype::U32, 1),
        Param::t_in("waves", Dtype::U32, 1),
        Param::t_in("step_slot", Dtype::U32, 1),
        // [E] 0 = 驻留命中（本波不搬）/ 1 = 需搬（多波档按它跳过命中专家）
        Param::t_in("page", Dtype::U32, 1),
        Param::t_in("dep", Dtype::F16, 2),
        Param::t_in("hg", Dtype::U8, 2),
        Param::t_in("hu", Dtype::U8, 2),
        Param::t_in("hd", Dtype::U8, 2),
        Param::t_in("hgs", Dtype::BF16, 2),
        Param::t_in("hus", Dtype::BF16, 2),
        Param::t_in("hds", Dtype::BF16, 2),
        Param::t_in("hgz", Dtype::U32, 2),
        Param::t_in("huz", Dtype::U32, 2),
        Param::t_in("hdz", Dtype::U32, 2),
        Param::t_out("dg", Dtype::U8, 2),
        Param::t_inout("du", Dtype::U8, 2),
        Param::t_inout("dd", Dtype::U8, 2),
        Param::t_inout("dgs", Dtype::BF16, 2),
        Param::t_inout("dus", Dtype::BF16, 2),
        Param::t_inout("dds", Dtype::BF16, 2),
        Param::t_inout("dgz", Dtype::U32, 2),
        Param::t_inout("duz", Dtype::U32, 2),
        Param::t_inout("ddz", Dtype::U32, 2),
        Param::sz("bg"),
        Param::sz("bu"),
        Param::sz("bd"),
        Param::sz("bgs"),
        Param::sz("bus"),
        Param::sz("bds"),
        Param::sz("bgz"),
        Param::sz("buz"),
        Param::sz("bdz"),
        Param::i32("e"),
        Param::i32("k"),
        Param::i32("wave"),
        Param::i32("mode"),
    ];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static MOE_PAGED_COPY_AWQ: KernelMeta = meta_of::<MoePagedCopyAwq>();

/// `owl_moe_paged_copy_awq_ring` —— ring staging 的九段搬运。
pub struct MoePagedCopyAwqRing;

#[kernel_tags("dom.elem", "role.elem", "phase.prefill", "quant.w4a16")]
impl KernelSpec for MoePagedCopyAwqRing {
    const ENTRY: &'static str = "owl_moe_paged_copy_awq_ring";
    const SRC: &'static str = "cu/elems/moe_paged.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("experts", Dtype::U32, 1),
        Param::t_in("dep", Dtype::F16, 0),
        Param::t_in("hg", Dtype::U8, 0),
        Param::t_in("hu", Dtype::U8, 0),
        Param::t_in("hd", Dtype::U8, 0),
        Param::t_in("hgs", Dtype::BF16, 0),
        Param::t_in("hus", Dtype::BF16, 0),
        Param::t_in("hds", Dtype::BF16, 0),
        Param::t_in("hgz", Dtype::U32, 0),
        Param::t_in("huz", Dtype::U32, 0),
        Param::t_in("hdz", Dtype::U32, 0),
        Param::t_out("dg", Dtype::U8, 0),
        Param::t_inout("du", Dtype::U8, 0),
        Param::t_inout("dd", Dtype::U8, 0),
        Param::t_inout("dgs", Dtype::BF16, 0),
        Param::t_inout("dus", Dtype::BF16, 0),
        Param::t_inout("dds", Dtype::BF16, 0),
        Param::t_inout("dgz", Dtype::U32, 0),
        Param::t_inout("duz", Dtype::U32, 0),
        Param::t_inout("ddz", Dtype::U32, 0),
        Param::sz("bg"),
        Param::sz("bu"),
        Param::sz("bd"),
        Param::sz("bgs"),
        Param::sz("bus"),
        Param::sz("bds"),
        Param::sz("bgz"),
        Param::sz("buz"),
        Param::sz("bdz"),
        Param::i32("e"),
        Param::i32("batch"),
        Param::i32("count"),
        Param::i32("r"),
        Param::i32("ring_off"),
    ];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static MOE_PAGED_COPY_AWQ_RING: KernelMeta = meta_of::<MoePagedCopyAwqRing>();

/// `owl_moe_paged_map_from_list` —— 第二刀：resident 槽 / host batch 的
/// `bounds[2s] + slot_map[s]` 生成（空槽清零，map GEMM 早退）。
pub struct MoePagedMapFromList;

#[kernel_tags("dom.elem", "role.elem", "phase.prefill", "quant.w4a16")]
impl KernelSpec for MoePagedMapFromList {
    const ENTRY: &'static str = "owl_moe_paged_map_from_list";
    const SRC: &'static str = "cu/elems/moe_paged.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("experts", Dtype::U32, 1),
        Param::t_in("res_slot", Dtype::U32, 1),
        Param::t_in("off", Dtype::F32, 1),
        Param::t_out("bounds", Dtype::F32, 1),
        Param::t_inout("slots", Dtype::U32, 1),
        Param::i32("n"),
        Param::i32("s"),
        Param::i32("batch"),
        Param::i32("count"),
        Param::i32("ring_off"),
        Param::i32("mode"),
    ];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static MOE_PAGED_MAP_FROM_LIST: KernelMeta = meta_of::<MoePagedMapFromList>();

/// `owl_moe_paged_silu_mul_map_f16` —— 只对本批 bounds 内的行做 silu(g)⊙u。
pub struct MoePagedSiluMulMapF16;

#[kernel_tags("dom.elem", "role.elem", "phase.prefill", "quant.w4a16")]
impl KernelSpec for MoePagedSiluMulMapF16 {
    const ENTRY: &'static str = "owl_moe_paged_silu_mul_map_f16";
    const SRC: &'static str = "cu/elems/moe_paged.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("g", Dtype::F16, 2),
        Param::t_in("u", Dtype::F16, 2),
        Param::t_in("bounds", Dtype::F32, 1),
        Param::t_in("slot_map", Dtype::U32, 1),
        Param::t_out("out", Dtype::F16, 2),
        Param::i32("n"),
        Param::i32("rows"),
        Param::i32("slots"),
    ];
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static MOE_PAGED_SILU_MUL_MAP_F16: KernelMeta = meta_of::<MoePagedSiluMulMapF16>();

/// `owl_moe_paged_slot_ids_f32_awq` —— 同 `MoePagedSlotIdsF32`，`dep` 槽换
/// U8（AWQ 的 copy 输出是 nibble 块）。执行边只取指针，核完全同一份。
pub struct MoePagedSlotIdsF32Awq;

#[kernel_tags(
    "dom.elem",
    "role.elem",
    "phase.prefill",
    "phase.decode",
    "quant.w4a16"
)]
impl KernelSpec for MoePagedSlotIdsF32Awq {
    const ENTRY: &'static str = "owl_moe_paged_slot_ids_f32_awq";
    const SRC: &'static str = "cu/elems/moe_paged.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("ids", Dtype::F32, 1),
        Param::t_in("weights", Dtype::F32, 1),
        Param::t_in("waves", Dtype::U32, 1),
        Param::t_in("step_slot", Dtype::U32, 1),
        Param::t_in("plan_count", Dtype::U32, 1),
        Param::t_in("dep", Dtype::U8, 2),
        Param::t_out("out_ids", Dtype::F32, 1),
        Param::t_inout("out_w", Dtype::F32, 1),
        Param::t_inout("off", Dtype::F32, 1),
        Param::i32("n"),
        Param::i32("e"),
        Param::i32("k"),
        Param::i32("wave"),
        Param::i32("single"),
    ];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static MOE_PAGED_SLOT_IDS_F32_AWQ: KernelMeta = meta_of::<MoePagedSlotIdsF32Awq>();

/// `owl_moe_paged_cpu_split` —— miss 专家按「行数 ≤ rows_max」划给 CPU（P0：只统计）。
pub struct MoePagedCpuSplit;

#[kernel_tags("dom.elem", "role.elem", "phase.prefill", "quant.w4a16")]
impl KernelSpec for MoePagedCpuSplit {
    const ENTRY: &'static str = "owl_moe_paged_cpu_split";
    const SRC: &'static str = "cu/elems/moe_paged.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("page", Dtype::U32, 1),
        Param::t_in("off", Dtype::F32, 1),
        Param::t_out("stat", Dtype::U32, 1),
        Param::i32("e"),
        Param::i32("rows_max"),
    ];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static MOE_PAGED_CPU_SPLIT: KernelMeta = meta_of::<MoePagedCpuSplit>();

/// `owl_moe_paged_slot_ids_f32` —— 每波把 entry 的 expert 映成槽号（非本波 = K）。
pub struct MoePagedSlotIdsF32;

#[kernel_tags("dom.elem", "role.elem", "phase.prefill", "phase.decode")]
impl KernelSpec for MoePagedSlotIdsF32 {
    const ENTRY: &'static str = "owl_moe_paged_slot_ids_f32";
    const SRC: &'static str = "cu/elems/moe_paged.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("ids", Dtype::F32, 1),
        Param::t_in("weights", Dtype::F32, 1),
        Param::t_in("waves", Dtype::U32, 1),
        Param::t_in("step_slot", Dtype::U32, 1),
        Param::t_in("plan_count", Dtype::U32, 1),
        Param::t_in("dep", Dtype::F8E4M3, 2),
        Param::t_out("out_ids", Dtype::F32, 1),
        Param::t_inout("out_w", Dtype::F32, 1),
        Param::t_inout("off", Dtype::F32, 1),
        Param::i32("n"),
        Param::i32("e"),
        Param::i32("k"),
        Param::i32("wave"),
        Param::i32("single"),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static MOE_PAGED_SLOT_IDS_F32: KernelMeta = meta_of::<MoePagedSlotIdsF32>();

/// `owl_moe_paged_gather_f16` —— 只 gather 命中 entry（weight != 0）。
pub struct MoePagedGatherF16;

#[kernel_tags("dom.elem", "role.elem", "phase.prefill", "phase.decode")]
impl KernelSpec for MoePagedGatherF16 {
    const ENTRY: &'static str = "owl_moe_paged_gather_f16";
    const SRC: &'static str = "cu/elems/moe_paged.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("x", Dtype::F16, 2),
        Param::t_in("token_ids", Dtype::F32, 1),
        Param::t_in("off", Dtype::F32, 1),
        Param::t_out("xe", Dtype::F16, 2),
        Param::i32("n"),
        Param::i32("h"),
        Param::i32("k"),
    ];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static MOE_PAGED_GATHER_F16: KernelMeta = meta_of::<MoePagedGatherF16>();

/// `owl_moe_paged_unpermute_f16` —— dispatch 序 → entry 原序（只写本波命中）。
pub struct MoePagedUnpermuteF16;

#[kernel_tags("dom.elem", "role.elem", "phase.prefill", "phase.decode")]
impl KernelSpec for MoePagedUnpermuteF16 {
    const ENTRY: &'static str = "owl_moe_paged_unpermute_f16";
    const SRC: &'static str = "cu/elems/moe_paged.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("ye", Dtype::F16, 2),
        Param::t_in("disp", Dtype::F32, 1),
        Param::t_in("ids_r", Dtype::F32, 1),
        Param::t_out("merged", Dtype::F16, 2),
        Param::i32("n"),
        Param::i32("h"),
        Param::i32("k"),
    ];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static MOE_PAGED_UNPERMUTE_F16: KernelMeta = meta_of::<MoePagedUnpermuteF16>();

/// `owl_moe_paged_combine_f16` —— entry 原序一次 top-k 求和（与 combine_f16 同序）。
pub struct MoePagedCombineF16;

#[kernel_tags("dom.elem", "role.elem", "phase.prefill", "phase.decode")]
impl KernelSpec for MoePagedCombineF16 {
    const ENTRY: &'static str = "owl_moe_paged_combine_f16";
    const SRC: &'static str = "cu/elems/moe_paged.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("merged", Dtype::F16, 2),
        Param::t_in("weights", Dtype::F32, 1),
        Param::t_out("y", Dtype::F16, 2),
        Param::i32("t"),
        Param::i32("k"),
        Param::i32("h"),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static MOE_PAGED_COMBINE_F16: KernelMeta = meta_of::<MoePagedCombineF16>();

/// `owl_moe_combine_masked_f16` —— 单波 paged 的 CPU-miss 掩码 combine。
/// route_w==0 的 entry 在读取未初始化 `disp pos` **之前**跳过。
pub struct MoePagedCombineMaskedF16;

#[kernel_tags("dom.elem", "role.elem", "phase.decode")]
impl KernelSpec for MoePagedCombineMaskedF16 {
    const ENTRY: &'static str = "owl_moe_combine_masked_f16";
    const SRC: &'static str = "cu/elems/moe_paged.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("ye", Dtype::F16, 2),
        Param::t_in("disp", Dtype::F32, 1),
        Param::t_in("route_w", Dtype::F32, 1),
        Param::t_out("y", Dtype::F16, 2),
        Param::i32("t"),
        Param::i32("k"),
        Param::i32("h"),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static MOE_PAGED_COMBINE_MASKED_F16: KernelMeta = meta_of::<MoePagedCombineMaskedF16>();
pub static ADD_F16: KernelMeta = meta_of::<AddF16>();
pub static ADD_BF16: KernelMeta = meta_of::<AddBf16>();
pub static SIGMOID_F16: KernelMeta = meta_of::<SigmoidF16>();
pub static SIGMOID_GATE_MUL_F16: KernelMeta = meta_of::<SigmoidGateMulF16>();

/// `owl_head_gate_expand_f16` —— per-head 标量门广播成 per-dim 门
/// （Spark-X2.6：g_proj 只存 hq 行，下游沿用 GateMul）。
pub struct HeadGateExpandF16;

#[kernel_tags("dom.elem", "role.elem")]
impl KernelSpec for HeadGateExpandF16 {
    const ENTRY: &'static str = "owl_head_gate_expand_f16";
    const SRC: &'static str = "cu/elems/head_gate_expand_f16.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("gate", Dtype::F16, 0),
        Param::sz("n"),
        Param::sz("hd"),
        Param::t_out("out", Dtype::F16, 0),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static HEAD_GATE_EXPAND_F16: KernelMeta = meta_of::<HeadGateExpandF16>();
/// `owl_hc_inject_f16` —— Qwen4 Hyper-Connection injection 融合。
///
/// 溯源：Strata `gr.hpp` / `fused_gr.cu`（MIT）的 `gr_read` inject 段；
/// 本文件为 owl Qwen4 F16 / H=2048 / HC=4 改写。
/// 输出 `[HC,T]`：每 (stream,token) 一个标量门 `2·sigmoid(dot/HC)`。
/// 2026-12-09 由 `[HC,T,H]` 收成标量表（广播交给 `hc_combine4` 在寄存器做）。
pub struct HcInjectF16;

#[kernel_tags("dom.elem", "role.elem")]
impl KernelSpec for HcInjectF16 {
    const ENTRY: &'static str = "owl_hc_inject_f16";
    const SRC: &'static str = "cu/elems/hc_inject_f16.cu";
    const PARAMS: &'static [Param] = &[
        // 拼接缓冲 [T, HC*H]（流 s 的列段 = s*H）；2026-12-06 由 4 指针收成 1 指针
        Param::t_in("xn", Dtype::F16, 2),
        Param::t_in("w", Dtype::F16, 2),
        Param::sz("t"),
        Param::sz("h"),
        Param::sz("hc"),
        Param::t_out("out", Dtype::F16, 2),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static HC_INJECT_F16: KernelMeta = meta_of::<HcInjectF16>();

/// `owl_hc_norm_concat_f16` —— 4 条 stream 的 group RMSNorm 直接写
/// `[T,4H]`（省 4 次 rmsnorm 发射 + concat 的整段读写）。
pub struct HcNormConcatF16;

#[kernel_tags("dom.elem", "role.norm", "phase.decode", "phase.prefill")]
impl KernelSpec for HcNormConcatF16 {
    const ENTRY: &'static str = "owl_hc_norm_concat_f16";
    const SRC: &'static str = "cu/elems/hc_fused.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("s0", Dtype::F16, 2),
        Param::t_in("s1", Dtype::F16, 2),
        Param::t_in("s2", Dtype::F16, 2),
        Param::t_in("s3", Dtype::F16, 2),
        Param::t_in("alpha", Dtype::F16, 1),
        Param::i32("T"),
        Param::i32("H"),
        Param::i32("hc"),
        Param::f32("eps"),
        Param::t_out("out", Dtype::F16, 2),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

/// `owl_hc_norm_concat_quant_f16` —— norm_concat + q8_1 (MMVQ 侧输出) 单核。
pub struct HcNormConcatQuantF16;

#[kernel_tags("dom.elem", "role.elem", "phase.decode")]
impl KernelSpec for HcNormConcatQuantF16 {
    const ENTRY: &'static str = "owl_hc_norm_concat_quant_f16";
    const SRC: &'static str = "cu/elems/hc_fused.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("s0", Dtype::F16, 2),
        Param::t_in("s1", Dtype::F16, 2),
        Param::t_in("s2", Dtype::F16, 2),
        Param::t_in("s3", Dtype::F16, 2),
        Param::t_in("alpha", Dtype::F16, 1),
        Param::t_inout("xq", Dtype::U8, 2),
        Param::i32("T"),
        Param::i32("H"),
        Param::i32("hc"),
        Param::f32("eps"),
        Param::t_out("out", Dtype::F16, 2),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

/// `owl_hc_combine4_f16` —— `out[c]=stream[c]+block_out⊙inj[c]` 单核。
pub struct HcCombineF16;

#[kernel_tags("dom.elem", "role.elem", "phase.decode", "phase.prefill")]
impl KernelSpec for HcCombineF16 {
    const ENTRY: &'static str = "owl_hc_combine4_f16";
    const SRC: &'static str = "cu/elems/hc_fused.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("s0", Dtype::F16, 2),
        Param::t_in("s1", Dtype::F16, 2),
        Param::t_in("s2", Dtype::F16, 2),
        Param::t_in("s3", Dtype::F16, 2),
        Param::t_in("block_out", Dtype::F16, 2),
        // **injection = [HC, T] 标量表**（2026-12-09：旧版是 4 个 [T,H] 平面，
        // 而生产者 `hc_inject` 每个 (c,token) 只会算出一个标量 ⇒ 白写 16.8 MB）
        Param::t_in("inj", Dtype::F16, 2),
        Param::i32("T"),
        Param::i32("H"),
        Param::i32("hc"),
        Param::t_out("out", Dtype::F16, 3),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

/// `owl_moe_combine_cpu_f16` —— CPU 专家行归约（P1 双轨制入口）：
/// `out[t,h] = routed[t,h] + Σ_{row[i]==t} weight[i] * cpu[i,h]`。
pub struct MoeCombineCpuF16;

#[kernel_tags("dom.elem", "role.elem", "phase.decode")]
impl KernelSpec for MoeCombineCpuF16 {
    const ENTRY: &'static str = "owl_moe_combine_cpu_f16";
    const SRC: &'static str = "cu/elems/moe_combine_cpu_f16.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("routed", Dtype::F16, 2),
        Param::t_in("cpu", Dtype::F16, 2),
        Param::t_in("row", Dtype::U32, 1),
        Param::t_in("weight", Dtype::F32, 1),
        Param::t_in("dep", Dtype::U32, 1),
        Param::i32("n"),
        Param::i32("T"),
        Param::i32("H"),
        Param::t_out("out", Dtype::F16, 2),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

/// `owl_moe_paged_split_page_f32`：按 page[] 把 route 平面拆成 hit/miss 两套。
pub struct MoePagedSplitPageF32;

#[kernel_tags("dom.elem", "role.elem", "phase.decode")]
impl KernelSpec for MoePagedSplitPageF32 {
    const ENTRY: &'static str = "owl_moe_paged_split_page_f32";
    const SRC: &'static str = "cu/elems/moe_paged.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("ids", Dtype::F32, 1),
        Param::t_in("weights", Dtype::F32, 1),
        Param::t_in("page", Dtype::U32, 1),
        Param::t_out("out", Dtype::F32, 1),
        Param::i32("n"),
        Param::i32("e"),
    ];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static MOE_PAGED_SPLIT_PAGE_F32: KernelMeta = meta_of::<MoePagedSplitPageF32>();

pub static MOE_COMBINE_CPU_F16: KernelMeta = meta_of::<MoeCombineCpuF16>();

/// `owl_moe_combine_cpu_f32` —— 与 f16 版同表达式，`cpu` 行是 F32。
pub struct MoeCombineCpuF32;

#[kernel_tags("dom.elem", "role.elem", "phase.decode")]
impl KernelSpec for MoeCombineCpuF32 {
    const ENTRY: &'static str = "owl_moe_combine_cpu_f32";
    const SRC: &'static str = "cu/elems/moe_combine_cpu_f16.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("routed", Dtype::F16, 2),
        Param::t_in("dep", Dtype::F16, 2),
        Param::t_in("cpu", Dtype::F32, 2),
        Param::t_in("row", Dtype::U32, 1),
        Param::t_in("weight", Dtype::F32, 1),
        Param::t_in("done", Dtype::U32, 1),
        Param::t_in("req", Dtype::U32, 1),
        Param::i32("n"),
        Param::i32("T"),
        Param::i32("H"),
        Param::t_out("out", Dtype::F16, 2),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static MOE_COMBINE_CPU_F32: KernelMeta = meta_of::<MoeCombineCpuF32>();

pub static HC_NORM_CONCAT_F16: KernelMeta = meta_of::<HcNormConcatF16>();
pub static HC_NORM_CONCAT_QUANT_F16: KernelMeta = meta_of::<HcNormConcatQuantF16>();
pub static HC_COMBINE_F16: KernelMeta = meta_of::<HcCombineF16>();

/// `owl_hc_mix_gate_f16` —— HC mix 的 gate/mean 融合。
///
/// 语义：`out[t,d] = (1/HC) Σ_c xn[c,t,d] · sigmoid(up[t,c*H+d])`；
/// 替代 4×narrow + 4×GateMul + add + scale 的 11 节点链。
pub struct HcMixGateF16;

#[kernel_tags("dom.elem", "role.elem")]
impl KernelSpec for HcMixGateF16 {
    const ENTRY: &'static str = "owl_hc_mix_gate_f16";
    const SRC: &'static str = "cu/elems/hc_inject_f16.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("xn", Dtype::F16, 2),
        Param::t_in("up", Dtype::F16, 2),
        Param::sz("t"),
        Param::sz("h"),
        Param::sz("hc"),
        Param::t_out("out", Dtype::F16, 2),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static HC_MIX_GATE_F16: KernelMeta = meta_of::<HcMixGateF16>();

/// `owl_hc_mix_gate_inject_f16` —— mix_gate + inject 合流（2026-12-09）：
/// `out = (1/HC)Σ_c xn[c]·σ(up[c])`；segment 0 另写 `inj[HC,T] = 2σ(dot/HC)`
pub struct HcCombineNormF16;

/// `owl_hc_combine_norm_f16` —— **HC combine4 + 4-stream norm_concat 单核**
/// （F1a，2026-12-10）。grid=(T,4)：一个 CTA 拥有 (token, stream) 的整行 ⇒
/// combine 的结果留在寄存器里直接做 group RMSNorm，省掉一次 `[4,T,H]` 回读
/// 与一发 `owl_hc_norm_concat_f16`（res 仍照写，下游 combine 还要它）。
/// 逐位同旧两核（combine 两次 f16 舍入 + 同归约树/同 blockDim）。
/// 前提：`hc == 4`、`H % 8 == 0`（生产 2048 ✓）。
#[kernel_tags("dom.elem", "role.elem", "phase.decode")]
impl KernelSpec for HcCombineNormF16 {
    const ENTRY: &'static str = "owl_hc_combine_norm_f16";
    const SRC: &'static str = "cu/elems/hc_fused.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("s0", Dtype::F16, 2),
        Param::t_in("s1", Dtype::F16, 2),
        Param::t_in("s2", Dtype::F16, 2),
        Param::t_in("s3", Dtype::F16, 2),
        Param::t_in("block_out", Dtype::F16, 2),
        Param::t_in("inj", Dtype::F16, 2),
        Param::t_in("alpha", Dtype::F16, 1),
        Param::i32("T"),
        Param::i32("H"),
        Param::i32("hc"),
        Param::f32("eps"),
        Param::t_inout("res_out", Dtype::F16, 3),
        Param::t_out("out", Dtype::F16, 2),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static HC_COMBINE_NORM_F16: KernelMeta = meta_of::<HcCombineNormF16>();

/// `owl_hc_combine_norm_quant_f16` —— combine_norm + q8_1 (MMVQ 侧输出)。
pub struct HcCombineNormQuantF16;

#[kernel_tags("dom.elem", "role.elem", "phase.decode")]
impl KernelSpec for HcCombineNormQuantF16 {
    const ENTRY: &'static str = "owl_hc_combine_norm_quant_f16";
    const SRC: &'static str = "cu/elems/hc_fused.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("s0", Dtype::F16, 2),
        Param::t_in("s1", Dtype::F16, 2),
        Param::t_in("s2", Dtype::F16, 2),
        Param::t_in("s3", Dtype::F16, 2),
        Param::t_in("block_out", Dtype::F16, 2),
        Param::t_in("inj", Dtype::F16, 2),
        Param::t_in("alpha", Dtype::F16, 1),
        Param::i32("T"),
        Param::i32("H"),
        Param::i32("hc"),
        Param::f32("eps"),
        Param::t_inout("res_out", Dtype::F16, 3),
        Param::t_inout("xq", Dtype::U8, 2),
        Param::t_out("out", Dtype::F16, 2),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static HC_COMBINE_NORM_QUANT_F16: KernelMeta = meta_of::<HcCombineNormQuantF16>();

pub struct HcUpMixF16;

/// `owl_hc_up_mix_f16` —— **HC up（W4A16 g32）+ mix 单核**（F3，2026-12-10）。
///
/// 旧链 `dense_gemm_w4a16_g32(up [4H,k]) → hc_mix_gate_inject` 两发（+ inject 侧同核）；
/// 本核把 up 的 fragment 留在寄存器里直接做
/// `out[t,d] = (1/4)·Σ_c xn[c,t,d]·σ(f16(up))` ⇒ `[T,4H]` 中间张量不落盘，
/// 且 `d` 的求和域（4 条 stream 的同列段）落在同一 CTA 内。
/// 逐位等价（up 侧同 tile body、mix 侧同 sigma/fma 序）。
/// **v4（2026-12-13）**：16 warp/CTA（4 stream × 4 个 8 列组）+ k 分两半滚 + dequant 走
/// f16 位型技巧（`f16(1024+q).bits = 0x6400+q`）⇒ 台子 8.5~9.0µs → 5.6~5.9µs，
/// 与旧链仍**逐字节相同**（门 `gpu_hc_up_mix_matches_chain`）。
/// inject 走**独立 CTA**（任务 = (c, token)），故 `grid = h/32 + 4·t`。
/// 前提：`k == 256`（hc_lowrank）、`hc == 4`、`h % 32 == 0`、`t ≤ 16`。
#[kernel_tags("dom.elem", "role.gemm", "phase.decode", "quant.w4a16", "quant.awq")]
impl KernelSpec for HcUpMixF16 {
    const ENTRY: &'static str = "owl_hc_up_mix_f16";
    const SRC: &'static str = "cu/elems/hc_up_mix.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("low", Dtype::F16, 2),
        Param::t_in("w", Dtype::U32, 2),
        Param::t_in("s", Dtype::F16, 2),
        Param::t_in("zp", Dtype::U32, 2),
        Param::t_in("xn", Dtype::F16, 2),
        Param::t_in("winj", Dtype::F16, 2),
        Param::i32("t"),
        Param::i32("h"),
        // inj 是**写出的 inout 参数**（与 HcMixGateInject 同形）：节点输出只有 out
        Param::t_inout("inj", Dtype::F16, 2),
        Param::t_out("out", Dtype::F16, 2),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static HC_UP_MIX_F16: KernelMeta = meta_of::<HcUpMixF16>();

/// `owl_w4a16_mm_gu2_f16` —— **W4A16 g32 家族 · gate⊕up 两矩阵单发**（2026-12-13，S1'）。
///
/// 一个 CTA 同时算 gate 与 up 两个矩阵（**共用 A staging / 共用一次发射**），
/// cp.async 2×2 级流水 + nibble 现 dequant（f16 位型技巧）+ K 切分 `nz`（`gridDim.z`），
/// partial 落 f32 `[2][nz][m][rows]`（g 段在前、u 段在后）。
/// 收尾由 `W4a16MmGu2FinishF32` 做「定序求和 + `f16(silu(f16(g))·f16(u))`」，
/// 与生产 `owl_silu_and_mul_f16` **同式**（`expf`，不是 `__expf`）。
/// 台子账：生产形状（rows=512/k=2048/m=5）**6.78µs/层 vs marlin 14.7µs = 2.16×**。
/// 前提：`rows % 32 == 0`、`cols % 128 == 0`、`m <= 16`、`(cols/128) % nz == 0`。
pub struct W4a16MmGu2F16;

#[kernel_tags("dom.elem", "role.gemm", "phase.decode", "quant.w4a16", "quant.awq")]
impl KernelSpec for W4a16MmGu2F16 {
    const ENTRY: &'static str = "owl_w4a16_mm_gu2_f16";
    const SRC: &'static str = "cu/elems/w4a16_mm.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("xe", Dtype::F16, 2),
        Param::t_in("wg", Dtype::U32, 2),
        Param::t_in("sg", Dtype::F16, 2),
        Param::t_in("zg", Dtype::U32, 2),
        Param::i32("rows"),
        Param::i32("cols"),
        Param::i32("groups"),
        Param::i32("n"),
        Param::i32("nchunk_per_z"),
        Param::t_out("part", Dtype::F32, 2),
        // ticket 收尾（2026-12-13）：每列块一个 u32 计数，最后到的 CTA 做定序求和+swiglu 并清零
        Param::t_inout("ticket", Dtype::U32, 2),
        Param::t_out("out", Dtype::F16, 2),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static W4A16_MM_GU2_F16: KernelMeta = meta_of::<W4a16MmGu2F16>();

/// `owl_w4a16_mm_gu2_finish_f32` —— gu2 的收尾：`out = f16(silu(f16(Σg)) · f16(Σu))`。
pub struct W4a16MmGu2FinishF32;

#[kernel_tags("dom.elem", "role.elem", "phase.decode")]
impl KernelSpec for W4a16MmGu2FinishF32 {
    const ENTRY: &'static str = "owl_w4a16_mm_gu2_finish_f32";
    const SRC: &'static str = "cu/elems/w4a16_mm.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("part", Dtype::F32, 2),
        Param::i32("nz"),
        Param::sz("zn"),
        Param::i32("n"),
        Param::i32("rows"),
        Param::t_out("out", Dtype::F16, 2),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static W4A16_MM_GU2_FINISH_F32: KernelMeta = meta_of::<W4a16MmGu2FinishF32>();

pub struct HcMixGateInjectF16;

#[kernel_tags("dom.elem", "role.elem")]
impl KernelSpec for HcMixGateInjectF16 {
    const ENTRY: &'static str = "owl_hc_mix_gate_inject_f16";
    const SRC: &'static str = "cu/elems/hc_inject_f16.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("xn", Dtype::F16, 2),
        Param::t_in("up", Dtype::F16, 2),
        Param::t_in("w", Dtype::F16, 2),
        Param::t_inout("inj", Dtype::F16, 2),
        Param::sz("t"),
        Param::sz("h"),
        Param::sz("hc"),
        Param::t_out("out", Dtype::F16, 2),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static HC_MIX_GATE_INJECT_F16: KernelMeta = meta_of::<HcMixGateInjectF16>();

pub struct HcMixGateInjectQuantF16;

#[kernel_tags("dom.elem", "role.elem", "phase.decode", "phase.verify")]
impl KernelSpec for HcMixGateInjectQuantF16 {
    const ENTRY: &'static str = "owl_hc_mix_gate_inject_quant_f16";
    const SRC: &'static str = "cu/elems/hc_inject_f16.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("xn", Dtype::F16, 2),
        Param::t_in("up", Dtype::F16, 2),
        Param::t_in("w", Dtype::F16, 2),
        Param::t_inout("inj", Dtype::F16, 2),
        Param::t_inout("xq", Dtype::U8, 2),
        Param::sz("t"),
        Param::sz("h"),
        Param::sz("hc"),
        Param::t_out("out", Dtype::F16, 2),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static HC_MIX_GATE_INJECT_QUANT_F16: KernelMeta = meta_of::<HcMixGateInjectQuantF16>();

/// `owl_scale_{f16,bf16}` —— 逐元素乘常数(成对指数移位;见 `cu/elems/scale.cu`
/// 头注:GGUF 块型 GEMM 的 F16 输出上限 65504 × BF16 草稿域 = 必须缩放)
pub struct ScaleF16;

#[kernel_tags("dom.elem", "role.elem")]
impl KernelSpec for ScaleF16 {
    const ENTRY: &'static str = "owl_scale_f16";
    const SRC: &'static str = "cu/elems/scale.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("x", Dtype::F16, 0),
        Param::i32("n"),
        Param::f32("scale"),
        Param::t_out("out", Dtype::F16, 0),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub struct ScaleBf16;

#[kernel_tags("dom.elem", "role.elem")]
impl KernelSpec for ScaleBf16 {
    const ENTRY: &'static str = "owl_scale_bf16";
    const SRC: &'static str = "cu/elems/scale.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("x", Dtype::BF16, 0),
        Param::i32("n"),
        Param::f32("scale"),
        Param::t_out("out", Dtype::BF16, 0),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static SCALE_F16: KernelMeta = meta_of::<ScaleF16>();
pub static SCALE_BF16: KernelMeta = meta_of::<ScaleBf16>();

/// `owl_scale_silu_f16` —— 逐元素 `silu(x * scale)`（scale 落盘一次 f16，
/// 与 `owl_scale_f16` 后接 `owl_silu_f16` 逐位一致；HC 链专用）
pub struct ScaleSiluF16;

#[kernel_tags("dom.elem", "role.elem")]
impl KernelSpec for ScaleSiluF16 {
    const ENTRY: &'static str = "owl_scale_silu_f16";
    const SRC: &'static str = "cu/elems/scale_silu.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("x", Dtype::F16, 0),
        Param::i32("n"),
        Param::f32("scale"),
        Param::t_out("out", Dtype::F16, 0),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static SCALE_SILU_F16: KernelMeta = meta_of::<ScaleSiluF16>();

/// `owl_add_shared_gated_f16` —— MoE shared-expert 收尾融合：
/// `routed + shared·σ(f16(sg))`，逐位等价 cast→expand→gate_mul→add 四节点链
pub struct AddSharedGatedF16;

#[kernel_tags("dom.elem", "role.elem")]
impl KernelSpec for AddSharedGatedF16 {
    const ENTRY: &'static str = "owl_add_shared_gated_f16";
    const SRC: &'static str = "cu/elems/add_shared_gated.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("routed", Dtype::F16, 2),
        Param::t_in("shared", Dtype::F16, 2),
        // 可以是连续 `[T,1]`，也可以是 `[T,E+1]` 的末列（合流档）。
        Param::t_in("sg", Dtype::F32, 2),
        Param::i32("sg_stride"),
        Param::i32("sg_col"),
        Param::sz("tokens"),
        Param::sz("hidden"),
        Param::t_out("out", Dtype::F16, 2),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static ADD_SHARED_GATED_F16: KernelMeta = meta_of::<AddSharedGatedF16>();
pub static CAST_F16_BF16: KernelMeta = meta_of::<CastF16Bf16>();
pub static CAST_BF16_F16: KernelMeta = meta_of::<CastBf16F16>();
pub static CONCAT_ROWS_F16: KernelMeta = meta_of::<ConcatRowsF16>();
pub static CONCAT_ROWS_F32: KernelMeta = meta_of::<ConcatRowsF32>();
pub static EMBED_F16: KernelMeta = meta_of::<EmbedF16>();
pub static EMBED_I8_F16: KernelMeta = meta_of::<EmbedI8F16>();
pub static ARGMAX_F32IDX_F16: KernelMeta = meta_of::<ArgmaxF32IdxF16>();
pub static ARGMAX_VALIDX_F16: KernelMeta = meta_of::<ArgmaxValIdxF16>();
pub static ARGMAX_VALIDX_ROWS_F16: KernelMeta = meta_of::<ArgmaxValIdxRowsF16>();
pub static ARGMAX_ROWS_F32IDX_F16: KernelMeta = meta_of::<ArgmaxRowsF32IdxF16>();
pub static TOPK16_F16: KernelMeta = meta_of::<Topk16F16>();

/// `owl_topk16_split_f16` —— split-K 段一(grid = rows×nparts):
/// 每块扫 vocab/nparts,uint4 向量载入 + 寄存器全展开插入 + warp 锦标赛归并
/// (2026-10-14 D2:旧单块核 grid=(rows,1,1) 只用 7/132 SM)
pub struct Topk16SplitF16;

#[kernel_tags("dom.elem", "role.sample", "phase.decode")]
impl KernelSpec for Topk16SplitF16 {
    const ENTRY: &'static str = "owl_topk16_split_f16";
    const SRC: &'static str = "cu/elems/dflash_topk.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("x", Dtype::F16, 2),
        Param::i32("vocab"),
        Param::i32("nparts"),
        Param::i32("rows"),
        // 单输出槽:值区 [rows*nparts*K] + 索引区(int32 位型)[rows*nparts*K]
        Param::t_out("tmp", Dtype::F32, 1),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static TOPK16_SPLIT_F16: KernelMeta = meta_of::<Topk16SplitF16>();

/// `owl_topk16_merge_f16` —— split-K 段二(一行一 warp,零同步):
/// nparts×16 候选 → top-16,输出布局与卷 `owl_topk16_f16` 逐位一致
pub struct Topk16MergeF16;

#[kernel_tags("dom.elem", "role.sample", "phase.decode")]
impl KernelSpec for Topk16MergeF16 {
    const ENTRY: &'static str = "owl_topk16_merge_f16";
    const SRC: &'static str = "cu/elems/dflash_topk.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("tmp", Dtype::F32, 1),
        Param::i32("nparts"),
        Param::i32("rows"),
        Param::i32("vocab"),
        Param::t_out("out", Dtype::F32, 1),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static TOPK16_MERGE_F16: KernelMeta = meta_of::<Topk16MergeF16>();

/// `owl_topk_merge_halves_f32` —— **两半表候选合并**(DFlash2 切档 propose 收割;
/// 2026-10-26 propose 刀3)。语义 = host `merge_topk_two_halves` 逐位同律:
/// (值降, id 升) 全序取前 K,rank1 的 id += half,丢弃 id 非有限的哨兵槽。
/// 输出单缓冲 [2·rows·K](值区 ‖ 索引区),可直接喂 `dflash.select`。
pub struct TopkMergeHalvesF32;

#[kernel_tags("dom.elem", "role.sample", "feat.dflash", "feat.spec", "phase.propose")]
impl KernelSpec for TopkMergeHalvesF32 {
    const ENTRY: &'static str = "owl_topk_merge_halves_f32";
    const SRC: &'static str = "cu/elems/topk_merge_halves.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("vals_a", Dtype::F32, 2),
        Param::t_in("ids_a", Dtype::F32, 2),
        Param::t_in("vals_b", Dtype::F32, 2),
        Param::t_in("ids_b", Dtype::F32, 2),
        Param::i32("half"),
        Param::i32("rows"),
        Param::i32("k"),
        Param::t_out("out", Dtype::F32, 1),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static TOPK_MERGE_HALVES_F32: KernelMeta = meta_of::<TopkMergeHalvesF32>();

/// `owl_topk32_split_f16` —— **K=32 twin**(分布式采样;同 K=16 版算术序)
pub struct Topk32SplitF16;

#[kernel_tags("dom.elem", "role.sample", "phase.decode")]
impl KernelSpec for Topk32SplitF16 {
    const ENTRY: &'static str = "owl_topk32_split_f16";
    const SRC: &'static str = "cu/elems/topk32.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("x", Dtype::F16, 2),
        // **vLLM 同语义全局惩罚**(2026-12-18):设备槽按全局 token id 查表。
        // - rep_bits: prompt ∪ output 位图(rep != 1 时读)
        // - out_bits: output 位图(frequency == 0 且 presence != 0 时读)
        // - out_counts: output 逐 token 计数(frequency != 0 时读)
        // - pen_scalars: [rep, presence, frequency](设备指针,逐轮可变)
        // - drafts: 本轮草稿前缀(全局 id;行 r 吃 drafts[..r])
        Param::t_in("rep_bits", Dtype::U32, 1),
        Param::t_in("out_bits", Dtype::U32, 1),
        Param::t_in("out_counts", Dtype::U32, 1),
        Param::t_in("pen_scalars", Dtype::F32, 1),
        Param::t_in("drafts", Dtype::U32, 1),
        Param::i32("vocab"),
        Param::i32("nparts"),
        Param::i32("rows"),
        Param::i32("vocab_offset"),
        Param::i32("n_drafts"),
        Param::t_out("tmp", Dtype::F32, 1),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static TOPK32_SPLIT_F16: KernelMeta = meta_of::<Topk32SplitF16>();

/// `owl_topk32_merge_f16` —— K=32 split-K 段二
pub struct Topk32MergeF16;

#[kernel_tags("dom.elem", "role.sample", "phase.decode")]
impl KernelSpec for Topk32MergeF16 {
    const ENTRY: &'static str = "owl_topk32_merge_f16";
    const SRC: &'static str = "cu/elems/topk32.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("tmp", Dtype::F32, 1),
        Param::i32("nparts"),
        Param::i32("rows"),
        Param::i32("vocab"),
        Param::t_out("out", Dtype::F32, 1),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static TOPK32_MERGE_F16: KernelMeta = meta_of::<Topk32MergeF16>();

// ============================================================================
// `elems.rs` 域 R1 补表
// (R1 补表 2026-10-13:声明从登记表派生,签名由 `op_tables` 门逐参互证)
// ============================================================================

/// `owl_add_f32` —— add.cu(R1 补表)
pub struct AddF32;

#[kernel_tags("dom.elem", "role.elem")]
impl KernelSpec for AddF32 {
    const ENTRY: &'static str = "owl_add_f32";
    const SRC: &'static str = "cu/elems/add.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("a", Dtype::F32, 0),
        Param::t_in("b", Dtype::F32, 0),
        Param::t_out("out", Dtype::F32, 0),
        Param::sz("n"),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

/// `owl_mul_f32` —— mul.cu(R1 补表)
pub struct MulF32;

#[kernel_tags("dom.elem", "role.elem")]
impl KernelSpec for MulF32 {
    const ENTRY: &'static str = "owl_mul_f32";
    const SRC: &'static str = "cu/elems/mul.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("a", Dtype::F32, 0),
        Param::t_in("b", Dtype::F32, 0),
        Param::t_out("out", Dtype::F32, 0),
        Param::sz("n"),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

/// `owl_mul_f16` —— mul.cu(R1 补表)
pub struct MulF16;

#[kernel_tags("dom.elem", "role.elem")]
impl KernelSpec for MulF16 {
    const ENTRY: &'static str = "owl_mul_f16";
    const SRC: &'static str = "cu/elems/mul.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("a", Dtype::F16, 0),
        Param::t_in("b", Dtype::F16, 0),
        Param::t_out("out", Dtype::F16, 0),
        Param::sz("n"),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

/// `owl_mul_bf16` —— mul.cu(R1 补表)
pub struct MulBf16;

#[kernel_tags("dom.elem", "role.elem")]
impl KernelSpec for MulBf16 {
    const ENTRY: &'static str = "owl_mul_bf16";
    const SRC: &'static str = "cu/elems/mul.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("a", Dtype::BF16, 0),
        Param::t_in("b", Dtype::BF16, 0),
        Param::t_out("out", Dtype::BF16, 0),
        Param::sz("n"),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

/// `owl_sigmoid_f32` —— sigmoid.cu(R1 补表)
pub struct SigmoidF32;

#[kernel_tags("dom.elem", "role.elem")]
impl KernelSpec for SigmoidF32 {
    const ENTRY: &'static str = "owl_sigmoid_f32";
    const SRC: &'static str = "cu/elems/sigmoid.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("x", Dtype::F32, 0),
        Param::t_out("out", Dtype::F32, 0),
        Param::sz("n"),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

/// `owl_silu_f32` —— silu.cu(R1 补表)
pub struct SiluF32;

#[kernel_tags("dom.elem", "role.elem")]
impl KernelSpec for SiluF32 {
    const ENTRY: &'static str = "owl_silu_f32";
    const SRC: &'static str = "cu/elems/silu.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("x", Dtype::F32, 0),
        Param::t_out("out", Dtype::F32, 0),
        Param::sz("n"),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

/// `owl_silu_f16` —— silu.cu(R1 补表)
pub struct SiluF16;

#[kernel_tags("dom.elem", "role.elem")]
impl KernelSpec for SiluF16 {
    const ENTRY: &'static str = "owl_silu_f16";
    const SRC: &'static str = "cu/elems/silu.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("x", Dtype::F16, 0),
        Param::t_out("out", Dtype::F16, 0),
        Param::sz("n"),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

/// `owl_matmul_f32` —— matmul.cu(R1 补表)
pub struct MatmulF32;

#[kernel_tags("dom.elem", "role.gemm")]
impl KernelSpec for MatmulF32 {
    const ENTRY: &'static str = "owl_matmul_f32";
    const SRC: &'static str = "cu/elems/matmul.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("a", Dtype::F32, 2),
        Param::t_in("b", Dtype::F32, 2),
        Param::t_out("out", Dtype::F32, 2),
        Param::i32("m"),
        Param::i32("k"),
        Param::i32("n"),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

/// `owl_matmul_nt_f32` —— matmul.cu(R1 补表)
pub struct MatmulNtF32;

#[kernel_tags("dom.elem", "role.gemm")]
impl KernelSpec for MatmulNtF32 {
    const ENTRY: &'static str = "owl_matmul_nt_f32";
    const SRC: &'static str = "cu/elems/matmul.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("a", Dtype::F32, 2),
        Param::t_in("b", Dtype::F32, 2),
        Param::t_out("out", Dtype::F32, 2),
        Param::i32("m"),
        Param::i32("k"),
        Param::i32("n"),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

/// `owl_cast_f16_f32` —— cast.cu(R1 补表)
pub struct CastF16F32;

#[kernel_tags("dom.elem", "role.elem")]
impl KernelSpec for CastF16F32 {
    const ENTRY: &'static str = "owl_cast_f16_f32";
    const SRC: &'static str = "cu/elems/cast.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("x", Dtype::F16, 0),
        Param::i32("n"),
        Param::t_out("out", Dtype::F32, 0),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

/// `owl_cast_f32_f16` —— cast.cu(R1 补表)
pub struct CastF32F16;

#[kernel_tags("dom.elem", "role.elem")]
impl KernelSpec for CastF32F16 {
    const ENTRY: &'static str = "owl_cast_f32_f16";
    const SRC: &'static str = "cu/elems/cast.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("x", Dtype::F32, 0),
        Param::i32("n"),
        Param::t_out("out", Dtype::F16, 0),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

/// `owl_cast_fp8_f16` —— **f16 → FP8 e4m3** 量化铸（视觉塔 fp8 GEMM；
/// `q = satfinite_e4m3(x·inv_scale)`，固定量程理由见 .cu 头）。
pub struct CastFp8F16;

#[kernel_tags("dom.elem", "role.elem", "quant.fp8", "feat.vision", "phase.prefill")]
impl KernelSpec for CastFp8F16 {
    const ENTRY: &'static str = "owl_cast_fp8_f16";
    const SRC: &'static str = "cu/elems/cast_fp8.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("x", Dtype::F16, 0),
        Param::i32("n"),
        // 量化乘数 = 448/量程（f32；随 tap 一起走线，图内常量）
        Param::f32("inv_scale"),
        Param::t_out("out", Dtype::F8E4M3, 0),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static CAST_FP8_F16: KernelMeta = meta_of::<CastFp8F16>();

/// `owl_cast_fp8_bf16` —— **BF16 → FP8 e4m3**（装载期设备铸臂；视觉塔权重源
/// 是 BF16 checkpoint，CPU 只搬原始字节、量化在 GPU）。
pub struct CastFp8Bf16;

#[kernel_tags("dom.elem", "role.elem", "quant.fp8", "feat.vision")]
impl KernelSpec for CastFp8Bf16 {
    const ENTRY: &'static str = "owl_cast_fp8_bf16";
    const SRC: &'static str = "cu/elems/cast_fp8.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("x", Dtype::BF16, 0),
        Param::i32("n"),
        Param::f32("inv_scale"),
        Param::t_out("out", Dtype::F8E4M3, 0),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static CAST_FP8_BF16: KernelMeta = meta_of::<CastFp8Bf16>();

/// `owl_embed_f32` —— embed_f32.cu(R1 补表)
pub struct EmbedF32;

#[kernel_tags("dom.elem", "role.embed")]
impl KernelSpec for EmbedF32 {
    const ENTRY: &'static str = "owl_embed_f32";
    const SRC: &'static str = "cu/elems/embed_f32.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("w", Dtype::F32, 2),
        Param::t_in("ids", Dtype::F32, 0),
        Param::sz("d_dim"),
        Param::t_out("out", Dtype::F32, 2),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

/// `owl_narrow_strided_f32` —— narrow_strided.cu(R1 补表)
pub struct NarrowStridedF32;

#[kernel_tags("dom.elem", "role.elem")]
impl KernelSpec for NarrowStridedF32 {
    const ENTRY: &'static str = "owl_narrow_strided_f32";
    const SRC: &'static str = "cu/elems/narrow_strided.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("src", Dtype::F32, 2),
        Param::sz("outer"),
        Param::sz("src_dim"),
        Param::sz("start"),
        Param::sz("out_dim"),
        Param::t_out("dst", Dtype::F32, 2),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

/// `owl_rope_half_partial_f16` —— rope_f32.cu(R1 补表)
pub struct RopeHalfPartialF16;

#[kernel_tags("dom.elem", "role.rope")]
impl KernelSpec for RopeHalfPartialF16 {
    const ENTRY: &'static str = "owl_rope_half_partial_f16";
    const SRC: &'static str = "cu/elems/rope_f32.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("x", Dtype::F16, 2),
        Param::t_in("cos_t", Dtype::F16, 2),
        Param::t_in("sin_t", Dtype::F16, 2),
        Param::t_in("pos", Dtype::F32, 2),
        Param::sz("heads"),
        Param::sz("head_dim"),
        Param::sz("half"),
        Param::t_out("out", Dtype::F16, 2),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

/// `owl_rope_half_partial_f16_split` —— decode 小 t 的 head 切分档（同 ABI，
/// 几何 `grid=(tokens, hs, 1)`，核按 `gridDim.y` 自行分段；2026-12-13 W15）
pub struct RopeHalfPartialF16Split;

#[kernel_tags("dom.elem", "role.rope")]
impl KernelSpec for RopeHalfPartialF16Split {
    const ENTRY: &'static str = "owl_rope_half_partial_f16_split";
    const SRC: &'static str = "cu/elems/rope_f32.cu";
    const PARAMS: &'static [Param] = RopeHalfPartialF16::PARAMS;
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

/// `owl_rope_half_partial_f32_split` —— 同上（f32 档）
pub struct RopeHalfPartialF32Split;

#[kernel_tags("dom.elem", "role.rope")]
impl KernelSpec for RopeHalfPartialF32Split {
    const ENTRY: &'static str = "owl_rope_half_partial_f32_split";
    const SRC: &'static str = "cu/elems/rope_f32.cu";
    const PARAMS: &'static [Param] = RopeHalfPartialF32::PARAMS;
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

/// `owl_rope_half_partial_f32` —— rope_f32.cu(R1 补表)
pub struct RopeHalfPartialF32;

#[kernel_tags("dom.elem", "role.rope")]
impl KernelSpec for RopeHalfPartialF32 {
    const ENTRY: &'static str = "owl_rope_half_partial_f32";
    const SRC: &'static str = "cu/elems/rope_f32.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("x", Dtype::F32, 2),
        Param::t_in("cos_t", Dtype::F32, 2),
        Param::t_in("sin_t", Dtype::F32, 2),
        Param::t_in("pos", Dtype::F32, 2),
        Param::sz("heads"),
        Param::sz("head_dim"),
        Param::sz("half"),
        Param::t_out("out", Dtype::F32, 2),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

/// `owl_derope_half_partial_f16` —— rope_f32.cu(逆 rope;KVMem raw K 落盘)
pub struct DeropeHalfPartialF16;

#[kernel_tags("dom.elem", "role.rope")]
impl KernelSpec for DeropeHalfPartialF16 {
    const ENTRY: &'static str = "owl_derope_half_partial_f16";
    const SRC: &'static str = "cu/elems/rope_f32.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("x", Dtype::F16, 2),
        Param::t_in("cos_t", Dtype::F16, 2),
        Param::t_in("sin_t", Dtype::F16, 2),
        Param::t_in("pos", Dtype::F32, 2),
        Param::sz("heads"),
        Param::sz("head_dim"),
        Param::sz("half"),
        Param::t_out("out", Dtype::F16, 2),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

/// `owl_derope_half_partial_f32` —— rope_f32.cu(逆 rope;KVMem raw K 落盘)
pub struct DeropeHalfPartialF32;

#[kernel_tags("dom.elem", "role.rope")]
impl KernelSpec for DeropeHalfPartialF32 {
    const ENTRY: &'static str = "owl_derope_half_partial_f32";
    const SRC: &'static str = "cu/elems/rope_f32.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("x", Dtype::F32, 2),
        Param::t_in("cos_t", Dtype::F32, 2),
        Param::t_in("sin_t", Dtype::F32, 2),
        Param::t_in("pos", Dtype::F32, 2),
        Param::sz("heads"),
        Param::sz("head_dim"),
        Param::sz("half"),
        Param::t_out("out", Dtype::F32, 2),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

/// `probe_ts_f16` —— ts_probe.cu(R1 补表)
pub struct ProbeTsF16;

#[kernel_tags("dom.elem", "role.elem")]
impl KernelSpec for ProbeTsF16 {
    const ENTRY: &'static str = "probe_ts_f16";
    const SRC: &'static str = "cu/probe/ts_probe.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("in", Dtype::F16, 2),
        Param::t_in("ts", Dtype::U32, 2),
        Param::sz("idx"),
        Param::sz("n"),
        Param::t_out("out", Dtype::F16, 2),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static OWL_ADD_F32: KernelMeta = meta_of::<AddF32>();
pub static OWL_MUL_F32: KernelMeta = meta_of::<MulF32>();
pub static OWL_MUL_F16: KernelMeta = meta_of::<MulF16>();
pub static OWL_MUL_BF16: KernelMeta = meta_of::<MulBf16>();
pub static OWL_SIGMOID_F32: KernelMeta = meta_of::<SigmoidF32>();
pub static OWL_SILU_F32: KernelMeta = meta_of::<SiluF32>();
pub static OWL_SILU_F16: KernelMeta = meta_of::<SiluF16>();
pub static OWL_MATMUL_F32: KernelMeta = meta_of::<MatmulF32>();
pub static OWL_MATMUL_NT_F32: KernelMeta = meta_of::<MatmulNtF32>();

/// `owl_router_matmul_nt_f32` —— **MoE router logits** 的 tiled F32 NT GEMM
/// （64×64×16 / 4×4 寄存器累加；只给 router 用，其它 f32 matmul 路径不动）。
pub struct RouterMatmulNtF32;

#[kernel_tags("dom.elem", "role.gemm", "phase.prefill", "phase.decode")]
impl KernelSpec for RouterMatmulNtF32 {
    const ENTRY: &'static str = "owl_router_matmul_nt_f32";
    const SRC: &'static str = "cu/elems/router_matmul.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("a", Dtype::F32, 2),
        Param::t_in("b", Dtype::F32, 2),
        Param::t_out("out", Dtype::F32, 2),
        Param::i32("m"),
        Param::i32("k"),
        Param::i32("n"),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static ROUTER_MATMUL_NT_F32: KernelMeta = meta_of::<RouterMatmulNtF32>();
pub static OWL_CAST_F16_F32: KernelMeta = meta_of::<CastF16F32>();
pub static OWL_CAST_F32_F16: KernelMeta = meta_of::<CastF32F16>();
pub static OWL_EMBED_F32: KernelMeta = meta_of::<EmbedF32>();
pub static OWL_NARROW_STRIDED_F32: KernelMeta = meta_of::<NarrowStridedF32>();

/// `owl_rope_half_partial_dual_f16` —— q/k 双路 rope（2026-12-13）
pub struct RopeHalfPartialDualF16;

#[kernel_tags("dom.elem", "role.rope")]
impl KernelSpec for RopeHalfPartialDualF16 {
    const ENTRY: &'static str = "owl_rope_half_partial_dual_f16";
    const SRC: &'static str = "cu/elems/rope_f32.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("xq", Dtype::F16, 2),
        Param::t_in("xk", Dtype::F16, 2),
        Param::t_in("cos_t", Dtype::F16, 2),
        Param::t_in("sin_t", Dtype::F16, 2),
        Param::t_in("pos", Dtype::F32, 2),
        Param::sz("q_heads"),
        Param::sz("k_heads"),
        Param::sz("head_dim"),
        Param::sz("half"),
        Param::t_inout("oq", Dtype::F16, 2),
        Param::t_out("ok", Dtype::F16, 2),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static OWL_ROPE_HALF_PARTIAL_DUAL_F16: KernelMeta = meta_of::<RopeHalfPartialDualF16>();
pub static OWL_ROPE_HALF_PARTIAL_F16: KernelMeta = meta_of::<RopeHalfPartialF16>();
pub static OWL_ROPE_HALF_PARTIAL_F32: KernelMeta = meta_of::<RopeHalfPartialF32>();
pub static OWL_ROPE_HALF_PARTIAL_F16_SPLIT: KernelMeta = meta_of::<RopeHalfPartialF16Split>();
pub static OWL_ROPE_HALF_PARTIAL_F32_SPLIT: KernelMeta = meta_of::<RopeHalfPartialF32Split>();
pub static OWL_DEROPE_HALF_PARTIAL_F16: KernelMeta = meta_of::<DeropeHalfPartialF16>();
pub static OWL_DEROPE_HALF_PARTIAL_F32: KernelMeta = meta_of::<DeropeHalfPartialF32>();
pub static PROBE_TS_F16: KernelMeta = meta_of::<ProbeTsF16>();

pub static QUANT_INT8_ROW_F16: KernelMeta = meta_of::<QuantInt8RowF16>();
pub static QUANT_INT8_ROW_BF16: KernelMeta = meta_of::<QuantInt8RowBf16>();

// ============================================================================
// W4A8 前置:激活 per-token int8 量化(S1c;2026-10-16)
// ============================================================================

/// `owl_quant_int8_row_f16` —— 激活 per-token int8 量化(**W4A8 的喂料手**;
/// 上游 `dynamic_scaled_int8_quant_kernel` 的逐点 port)。
///
/// 语义:`scales[row] = max|x[row,:]|/127 · mul`;`q = cvt.rni.sat.s8(x · 127/absmax)`
/// (round-nearest-even + 饱和;零行 ⇒ 整行 0)。`mul` = **权重侧全局因子**
/// (`pack_marlin_s_a8` 第二返回值 `max/4096`;它是**每层常量**,由调用方折入,
/// 这样运行时零额外发射 —— 见设计卷 §9.2③)。
///
/// 槽:`x(f16,2) / rows(i32) / cols(i32) / mul(f32) / scales(f32,2,写) / q(u8,2,出)`
/// —— `scales` 声明为 `t_in`(由调用方备块,同 xqa 的 `wr`/`scratch` 先例),
/// `q` 才是本算子回传的输出槽(字节承载 int8,与 W4A8 GEMM 的 `a` 槽同惯例:
/// 同一块要能同时满足两算子的 dtype/rank 事实门)。
pub struct QuantInt8RowF16;

#[kernel_tags("dom.elem", "role.elem", "quant.w4a8", "phase.decode", "phase.load")]
impl KernelSpec for QuantInt8RowF16 {
    const ENTRY: &'static str = "owl_quant_int8_row_f16";
    const SRC: &'static str = "cu/elems/quant_int8_row.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("x", Dtype::F16, 2),
        Param::i32("rows"),
        Param::i32("cols"),
        // **设备标量块** f32[1]:权重侧全局因子(装载期由尺度数据算出 ⇒
        // 走 host 标量要给装载器开旁路;设备块与 vLLM `input_global_scale` 同构)
        Param::t_in("mul", Dtype::F32, 1),
        // 写出槽:per-token 尺度 [rows,1](调用方备块)
        Param::t_in("scales", Dtype::F32, 2),
        Param::t_out("q", Dtype::I8, 2),
    ];
    // 出参是 int8:有限性律不适用(饱和已由 `cvt.rni.sat` 保证)—— 故 LAWS 空,
    // 靠**核内饱和 + 回读对拍**（tests/quant_int8_row_probe.rs）守门
    const LAWS: &'static [Law] = &[];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

/// `owl_quant_int8_row_bf16` —— 同上,入 f16 → bf16(草稿/DFlash2 路备用)
pub struct QuantInt8RowBf16;

#[kernel_tags("dom.elem", "role.elem", "quant.w4a8", "phase.decode", "phase.load")]
impl KernelSpec for QuantInt8RowBf16 {
    const ENTRY: &'static str = "owl_quant_int8_row_bf16";
    const SRC: &'static str = "cu/elems/quant_int8_row.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("x", Dtype::BF16, 2),
        Param::i32("rows"),
        Param::i32("cols"),
        Param::t_in("mul", Dtype::F32, 1),
        Param::t_in("scales", Dtype::F32, 2),
        Param::t_out("q", Dtype::I8, 2),
    ];
    const LAWS: &'static [Law] = &[];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

/// `owl_mean_k_block_f16` —— KVMem Mean-K 块级归约（f16 主池）。
///
/// 输入 = kNHD 池页（`[nb,page,hkv,hd]`）+ 该块的 cos/sin（rotate-half，
/// f32）+ 物理页号表；每线程对一个 dim 做 page 个 token 的逆 RoPE 累加，
/// 出口 f16 均值（布局 `[block][layer][hkv][hd]`）。只读池，不写池。
pub struct MeanKBlockF16;

#[kernel_tags(
    "dom.elem",
    "role.elem",
    "role.kv_read",
    "phase.prefill",
    "kv.main.f16"
)]
impl KernelSpec for MeanKBlockF16 {
    const ENTRY: &'static str = "owl_mean_k_block_f16";
    const SRC: &'static str = "cu/elems/mean_k.cu";
    const PARAMS: &'static [Param] = &[
        // 池句柄按扁平字节账传（f16 = 元素账；核内按 kNHD 元素序寻址）
        Param::t_in("key_cache", Dtype::F16, 1),
        Param::t_in("cos_t", Dtype::F32, 2),
        Param::t_in("sin_t", Dtype::F32, 2),
        Param::t_in("phys", Dtype::U32, 1),
        Param::i32("page"),
        Param::i32("hkv"),
        Param::i32("hd"),
        Param::i32("half"),
        Param::i32("layer"),
        Param::i32("layers"),
        Param::t_out("out", Dtype::F16, 2),
    ];
    const POOL: &'static [PoolAccess] = &[PoolAccess::read(
        pools::KV_MAIN,
        LayoutTag::Knhd,
        Dtype::F16,
    )];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
    const SHAPE: crate::spec::ShapeFamily = crate::spec::ShapeFamily {
        kv_dtype: Some(Dtype::F16),
        head_dim: &[128, 256],
        page: &[16, 32, 64, 128],
        grp: None,
        tile: None,
    };
}

/// `owl_mean_k_block_fp8` —— 同上，主池 e4m3（1B/elem，裸 e4m3 无 scale）。
pub struct MeanKBlockFp8;

#[kernel_tags(
    "dom.elem",
    "role.elem",
    "role.kv_read",
    "phase.prefill",
    "kv.main.fp8"
)]
impl KernelSpec for MeanKBlockFp8 {
    const ENTRY: &'static str = "owl_mean_k_block_fp8";
    const SRC: &'static str = "cu/elems/mean_k.cu";
    const PARAMS: &'static [Param] = &[
        // fp8 池以 U32 承载（bytes/4）；核内按字节元素序寻址
        Param::t_in("key_cache", Dtype::U32, 1),
        Param::t_in("cos_t", Dtype::F32, 2),
        Param::t_in("sin_t", Dtype::F32, 2),
        Param::t_in("phys", Dtype::U32, 1),
        Param::i32("page"),
        Param::i32("hkv"),
        Param::i32("hd"),
        Param::i32("half"),
        Param::i32("layer"),
        Param::i32("layers"),
        Param::t_out("out", Dtype::F16, 2),
    ];
    const POOL: &'static [PoolAccess] = &[PoolAccess::read(
        pools::KV_MAIN,
        LayoutTag::Knhd,
        Dtype::F8E4M3,
    )];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
    const SHAPE: crate::spec::ShapeFamily = crate::spec::ShapeFamily {
        kv_dtype: Some(Dtype::F8E4M3),
        head_dim: &[128, 256],
        page: &[16, 32, 64, 128],
        grp: None,
        tile: None,
    };
}

pub static OWL_MEAN_K_BLOCK_F16: KernelMeta = meta_of::<MeanKBlockF16>();
pub static OWL_MEAN_K_BLOCK_FP8: KernelMeta = meta_of::<MeanKBlockFp8>();

// ============================================================================
// **page-softmax 召回打分**(2026-10-28;参照实现 `page_softmax_scores` 设备版)
// ============================================================================
//
// 三段一组(逐层发射;scratch `[W,hq,nb]` f16 逐层复用):
// ① logits → ② 逐 (t,h) 的 max/Σexp → ③ 逐块累加（无原子）。
// 语义 = `owl_store::score_blocks(ScoreMode::SoftmaxMean)`：
// `out[b] = (1/(L·hq)) · Σ_t Σ_h softmax_b(q[t,h]·mk[b,g(h)]·scale)`。
//
// **为什么上设备**：softmax 非线性 ⇒ token/GQA 头**不可折叠** ⇒ host 代价
// `W×L×hq×nb×hd`（72k/2240 块 ≈ 28 GFLOP，实测 4.4 s/边界）。

/// ① `owl_kvscore_logits_f16` —— 块瓦片 × 单 token 出 logits。
pub struct KvScoreLogitsF16;

#[kernel_tags("dom.elem", "role.kv_read", "phase.prefill")]
impl KernelSpec for KvScoreLogitsF16 {
    const ENTRY: &'static str = "owl_kvscore_logits_f16";
    const SRC: &'static str = "cu/elems/page_softmax.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("q", Dtype::F16, 2),   // [W, hq, hd]（去位置后的 q̃）
        Param::t_in("mk", Dtype::F16, 2),  // [nb, hkv, hd]（本层 mean-K）
        Param::t_in("gqa", Dtype::U32, 1), // [hq] ⇒ kv 头(u32 承载;核内按 int 读)
        Param::i32("W"),
        Param::i32("hq"),
        Param::i32("hkv"),
        Param::i32("hd"),
        Param::i32("nb"),
        Param::f32("scale"),
        Param::t_out("z", Dtype::F16, 2), // [W, hq, nb]
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
    const SHAPE: crate::spec::ShapeFamily = crate::spec::ShapeFamily {
        kv_dtype: Some(Dtype::F16),
        head_dim: &[128, 256],
        page: &[32],
        grp: None,
        tile: None,
    };
}

/// ② `owl_kvscore_maxsum` —— 逐 (t,h) 的行 max 与 Σexp。
pub struct KvScoreMaxSum;

#[kernel_tags("dom.elem", "role.kv_read", "phase.prefill")]
impl KernelSpec for KvScoreMaxSum {
    const ENTRY: &'static str = "owl_kvscore_maxsum";
    const SRC: &'static str = "cu/elems/page_softmax.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("z", Dtype::F16, 2),
        Param::i32("W"),
        Param::i32("hq"),
        Param::i32("nb"),
        Param::t_out("ms_out", Dtype::F32, 2), // [W, hq, 2]
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

/// ③ `owl_kvscore_acc` —— 逐块累加（每块只属一个 CTA ⇒ 无原子）。
pub struct KvScoreAcc;

#[kernel_tags("dom.elem", "role.kv_read", "phase.prefill")]
impl KernelSpec for KvScoreAcc {
    const ENTRY: &'static str = "owl_kvscore_acc";
    const SRC: &'static str = "cu/elems/page_softmax.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("z", Dtype::F16, 2),
        Param::t_in("ms", Dtype::F32, 2),
        Param::i32("W"),
        Param::i32("hq"),
        Param::i32("nb"),
        Param::i32("layers"),
        Param::t_out("out", Dtype::F32, 2), // [nb]（跨层累加）
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static OWL_KVSCORE_LOGITS_F16: KernelMeta = meta_of::<KvScoreLogitsF16>();
pub static OWL_KVSCORE_MAXSUM: KernelMeta = meta_of::<KvScoreMaxSum>();
pub static OWL_KVSCORE_ACC: KernelMeta = meta_of::<KvScoreAcc>();

// ── 视觉塔 int8 档(2026-12-10)───────────────────────────────────────────────
/// `owl_i8_gemm_deq_f16` —— int8 GEMM 的**反量化尾巴**:
/// `y[t,r] = (sa[t]·sw[r])·acc[t,r] + bias[r]`,gelu=1 时再套 erf GELU。
///
/// 为什么两步:CUTLASS 2.x 默认 epilogue 在 `int32` 累加时只允许 int4/int8 输出
/// (`default_epilogue_tensor_op.h` static_assert);出 f16 需 visitor/EVT。
/// 当前路线 = `owl_i8_gemm_c32`(CUTLASS,预编)→ 本核。
pub struct I8GemmDeqF16;

#[kernel_tags("dom.elem", "role.elem", "quant.int8", "feat.vision", "phase.prefill")]
impl KernelSpec for I8GemmDeqF16 {
    const ENTRY: &'static str = "owl_i8_gemm_deq_f16";
    const SRC: &'static str = "cu/elems/i8_gemm_deq.cu";
    const PARAMS: &'static [Param] = &[
        // int32 累加器:表里没有 I32 变体,U32 = 4B 载体(逐元素语义见 .cu)
        Param::t_in("acc", Dtype::U32, 2),
        Param::t_out("y", Dtype::F16, 2),
        Param::t_in("sa", Dtype::F32, 1),
        Param::t_in("sw", Dtype::F32, 1),
        Param::t_in("bias", Dtype::F16, 1),
        Param::i32("tokens"),
        Param::i32("rows"),
        Param::i32("gelu"),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static I8_GEMM_DEQ_F16: KernelMeta = meta_of::<I8GemmDeqF16>();

pub struct GemvF16;

#[kernel_tags("dom.elem", "role.gemm", "phase.decode")]
impl KernelSpec for GemvF16 {
    const ENTRY: &'static str = "owl_gemv_f16";
    const SRC: &'static str = "cu/elems/gemv_f16.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("x", Dtype::F16, 2),
        Param::t_in("w", Dtype::F16, 2),
        Param::t_out("out", Dtype::F16, 2),
        Param::i32("m"),
        Param::i32("k"),
        Param::i32("n"),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}
pub static GEMV_F16: KernelMeta = meta_of::<GemvF16>();

/// `owl_gemv_f16_multi` —— **F16 小 m（2..=8）按行铺开 GEMM**（4 warp/CTA 各 1 行，
/// grid=n/4；权重读一遍，x 分块进 shared）。补 F16 稠密件（GDN 投影）在 verify
/// 走 cuBLAS 低占用 GEMM 的缺口。
pub struct GemvF16Multi;

#[kernel_tags("dom.elem", "role.gemv", "phase.decode")]
impl KernelSpec for GemvF16Multi {
    const ENTRY: &'static str = "owl_gemv_f16_multi";
    const SRC: &'static str = "cu/elems/gemv_f16.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("x", Dtype::F16, 2),
        Param::t_in("w", Dtype::F16, 2),
        Param::t_out("out", Dtype::F16, 2),
        Param::i32("m"),
        Param::i32("k"),
        Param::i32("n"),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}
pub static GEMV_F16_MULTI: KernelMeta = meta_of::<GemvF16Multi>();

/// `owl_gemm_f16_smallm_f16` —— **F16 小 m（1..=8）张量核 GEMM**
/// （GDN `in_proj_qkv` 等 F16 稠密投影的 decode/verify 档；BN=32/BK=64/K4，
/// cp.async 双缓冲 + m16n8k16 mma，red 与 A 复用 shared union）。
pub struct GemmF16SmallmF16;

#[kernel_tags("dom.elem", "role.gemm", "phase.decode", "phase.prefill")]
impl KernelSpec for GemmF16SmallmF16 {
    const ENTRY: &'static str = "owl_gemm_f16_smallm_f16";
    const SRC: &'static str = "cu/elems/gemm_f16_smallm.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("x", Dtype::F16, 2),
        Param::t_in("w", Dtype::F16, 2),
        Param::t_out("out", Dtype::F16, 2),
        Param::i32("m"),
        Param::i32("k"),
        Param::i32("n"),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}
pub static GEMM_F16_SMALLM_F16: KernelMeta = meta_of::<GemmF16SmallmF16>();

pub struct MoeRouterRankF32;

#[kernel_tags("dom.elem", "role.elem", "phase.decode")]
impl KernelSpec for MoeRouterRankF32 {
    const ENTRY: &'static str = "owl_moe_router_rank_f32";
    const SRC: &'static str = "cu/elems/moe_router.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("logits", Dtype::F32, 2),
        Param::t_in("scratch", Dtype::F32, 0),
        Param::t_inout("weights", Dtype::F32, 1),
        Param::t_inout("ids", Dtype::F32, 1),
        Param::t_inout("disp", Dtype::F32, 1),
        Param::t_inout("inv", Dtype::U32, 1),
        Param::t_inout("route", Dtype::F32, 1),
        Param::t_out("off", Dtype::F32, 1),
        Param::i32("t"),
        Param::i32("e"),
        Param::i32("lstride"),
        Param::i32("k"),
        Param::i32("norm_topk"),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}
pub static MOE_ROUTER_RANK_F32: KernelMeta = meta_of::<MoeRouterRankF32>();

#[cfg(test)]
mod tests {
    use super::*;

    /// **常量 ↔ 声明面锁**(2026-10-16):`CONCAT_ROWS_SLOTS` 必须等于两张表里
    /// `i0..i{n-1}` 的个数 —— 改核时忘改常量 = 本门红(否则 engine 的
    /// 固定槽树会静默 pad 到错槽数)。
    #[test]
    fn concat_rows_slots_lock() {
        for m in [&CONCAT_ROWS_F16, &CONCAT_ROWS_F32] {
            let slots = m
                .params
                .iter()
                .filter(|p| {
                    p.name
                        .strip_prefix('i')
                        .is_some_and(|n| n.parse::<usize>().is_ok())
                })
                .count();
            assert_eq!(
                slots, CONCAT_ROWS_SLOTS,
                "{}: 输入槽数 {slots} ≠ CONCAT_ROWS_SLOTS {CONCAT_ROWS_SLOTS}",
                m.entry
            );
        }
    }
}
