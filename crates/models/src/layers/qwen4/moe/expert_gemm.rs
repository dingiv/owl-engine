//! Qwen4 expert 权重（**block-FP8**）的 GPU 矩阵乘声明面（2026-12-04）。
//!
//! Qwen4 官方 checkpoint 的 routed expert 权重是：
//!
//! ```text
//! weight      [rows, cols]  F8_E4M3      （e4m3 位模式，不是 int8 数值）
//! scale_inv   [ceil(rows/128), ceil(cols/128)] F32
//! value[r,c]  = e4m3(weight[r,c]) * scale_inv[r/128, c/128]
//! ```
//!
//! 本模块只做**形状/dtype 校验 + 语义声明**；算术在
//! `elems.gemm_f8w_a16_tc_mt_{f16,bf16}`（`cu/elems/gemm_f8w_a16_tc.cu`）。
//! 该核按 128×128 块网格取 scale（**不摊成 per-row**），sm86 上把 `e4m3`
//! 在 MMA fragment 组装处转成 f16 并乘块缩放 —— 不落 33GB 的 f16 展开副本。
//!
//! 错误语义：形状/dtype 不符 ⇒ 返回毒化张量（响亮），不做隐式 cast/补零。

use crate::contract::Dtype;
use crate::ops::SemanticKernel;
use crate::TensorOps;

/// 官方 checkpoint 的块缩放粒度（`qwen4_fp8::BLOCK`）。
pub const F8_SCALE_BLOCK: usize = 128;

/// 一次 block-FP8 expert GEMM：`y[T, rows] = x[T, cols] · w[rows, cols]ᵀ`。
///
/// - `w`：`[rows, cols]` **F8E4M3**；
/// - `scale`：`[ceil(rows/128), ceil(cols/128)]` **F32**（`weight_scale_inv`）；
/// - `x`：`[tokens, cols]` **F16 / BF16**；
/// - 返回 `[tokens, rows]`，dtype 随 `x`。
///
/// 约束（与核/driver 同源）：`cols % 128 == 0`、`tokens >= 1`、`rows > 0`。
pub fn expert_gemm(w: &TensorOps, scale: &TensorOps, x: &TensorOps, tokens: usize) -> TensorOps {
    let ws = w.shape();
    let ss = scale.shape();
    let xs = x.shape();
    let out_dtype = x.dtype;
    let bad = |detail: String| {
        TensorOps::poisoned(
            out_dtype,
            vec![tokens, ws.first().copied().unwrap_or(0)],
            detail,
        )
    };

    if ws.len() != 2 || ws[0] == 0 {
        return bad(format!("expert_gemm: w 必须是 [rows,cols]，得到 {ws:?}"));
    }
    let (rows, cols) = (ws[0], ws[1]);
    if xs != [tokens, cols] {
        return bad(format!(
            "expert_gemm: x {xs:?} ≠ [tokens={tokens}, cols={cols}]"
        ));
    }
    if w.dtype != Dtype::F8E4M3 {
        return bad(format!(
            "expert_gemm: w 必须是 F8E4M3（block-FP8），得到 {:?}",
            w.dtype
        ));
    }
    if scale.dtype != Dtype::F32 {
        return bad(format!(
            "expert_gemm: scale 必须是 F32，得到 {:?}",
            scale.dtype
        ));
    }
    let want_scale = [rows.div_ceil(F8_SCALE_BLOCK), cols.div_ceil(F8_SCALE_BLOCK)];
    if ss != want_scale {
        return bad(format!(
            "expert_gemm: scale {ss:?} ≠ {want_scale:?}（128×128 块网格）"
        ));
    }
    if !cols.is_multiple_of(F8_SCALE_BLOCK) {
        return bad(format!(
            "expert_gemm: cols {cols} 必须是 {F8_SCALE_BLOCK} 的整数倍（BK=64 不得跨 scale 块）"
        ));
    }
    if tokens == 0 {
        return bad("expert_gemm: tokens 必须 >= 1".into());
    }
    let nkb = cols / F8_SCALE_BLOCK;

    // decode（单 token）走带宽形态 GEMV：MT GEMM 在 tokens=1 时只有
    // `rows/128` 个 CTA（实测 [1024,2048] 127 µs），GEMV 按行铺满。
    // 阈值 = 1：GEMV 的 grid.y 是 token（**每个 token 各读一遍权重**），
    // 多 token 时必须走 MT 的分块复用（tokens=8 时 GEMV 已慢 3×）。
    if matches!(x.dtype, Dtype::F16) && tokens == 1 {
        let qsplit = owl_kernels::driver::elems::gemv_f8w_qsplit(cols);
        return TensorOps::call(SemanticKernel::GemvF8wF16)
            .arg(w)
            .arg(scale)
            .arg(x)
            .arg_i32(rows as i32)
            .arg_i32(cols as i32)
            .arg_i32(tokens as i32)
            .arg_i32(nkb as i32)
            .arg_i32(qsplit as i32)
            .aux(&[rows, cols, tokens])
            .with_shape(out_dtype, vec![tokens, rows]);
    }

    let kern = match x.dtype {
        Dtype::F16 => SemanticKernel::GemmF8wA16TcMtF16,
        Dtype::BF16 => SemanticKernel::GemmF8wA16TcMtBf16,
        other => return bad(format!("expert_gemm: 激活只接 F16/BF16，得到 {other:?}")),
    };
    TensorOps::call(kern)
        .arg(w)
        .arg(scale)
        .arg(x)
        .arg_i32(rows as i32)
        .arg_i32(cols as i32)
        .arg_i32(tokens as i32)
        .arg_i32(nkb as i32)
        .aux(&[rows, cols, tokens])
        .with_shape(out_dtype, vec![tokens, rows])
}

/// **GGUF 专家 GEMM**（槽间接 MMVQ；2026-12-13，Qwen4 GGUF 点火）。
///
/// 形态（与稠密 `gguf.gemm` **同体同算术**，只多一层槽间接 + 分组派发）：
/// - `bank` = 槽 bank 字节块 `[slots·rows, row_bytes]`（逐槽整块）；
/// - `off` = `[slots+1]` F32，本族统一的**分组派发区间**（slot → entry 段）；
/// - `src_row` = `[entries]` F32（`Some` ⇒ A 行 gather；`None` ⇒ entry 自身行）；
/// - `xq` = q8_1 激活 `[entries, k/32·36]`；
/// - 输出 `[entries, out_ld]`，写 `out_off` 起 `rows` 列；**输出行恒按 entry 序**。
///
/// 错误语义：形状/dtype/块宽不符 ⇒ 毒化张量（响亮），不做隐式 cast。
#[allow(clippy::too_many_arguments)]
pub fn expert_gguf_gemm(
    bank: &TensorOps,
    ty: crate::formats::gguf::GgmlTy,
    off: &TensorOps,
    src_row: Option<&TensorOps>,
    xq: &TensorOps,
    entries: usize,
    rows: usize,
    k: usize,
    k_padded: usize,
    slots: usize,
    out_off: usize,
    out_ld: usize,
) -> TensorOps {
    let bad = |detail: String| TensorOps::poisoned(Dtype::F16, vec![entries, out_ld], detail);
    let (be, bb) = ty.block();
    if !k.is_multiple_of(be) {
        return bad(format!(
            "expert_gguf_gemm: k {k} 不是 {} 块宽 {be} 的整倍",
            ty.name()
        ));
    }
    if !k_padded.is_multiple_of(32) || k_padded < k {
        return bad(format!(
            "expert_gguf_gemm: k_padded {k_padded} 必须 ≥ k {k} 且 32 整倍"
        ));
    }
    let row_bytes = k / be * bb;
    let bs = bank.shape();
    if bs.len() != 2 || bs[1] != row_bytes || bank.dtype != Dtype::U8 {
        return bad(format!(
            "expert_gguf_gemm: bank {bs:?}/{:?} ≠ [{slots}·{rows}, {row_bytes}] U8",
            bank.dtype
        ));
    }
    if bs[0] != slots * rows {
        return bad(format!(
            "expert_gguf_gemm: bank 行数 {} ≠ slots {slots} × rows {rows}",
            bs[0]
        ));
    }
    if off.shape() != [slots + 1] || off.dtype() != Dtype::F32 {
        return bad(format!(
            "expert_gguf_gemm: off {:?}/{:?} 必须是 [{}] F32",
            off.shape(),
            off.dtype(),
            slots + 1
        ));
    }
    if let Some(sr) = src_row {
        if sr.shape() != [entries] || sr.dtype() != Dtype::F32 {
            return bad(format!(
                "expert_gguf_gemm: src_row {:?}/{:?} 必须是 [{entries}] F32",
                sr.shape(),
                sr.dtype()
            ));
        }
    }
    let xs = xq.shape();
    let want_xq = [entries, k_padded / 32 * 36];
    if xs != want_xq || xq.dtype != Dtype::U8 {
        return bad(format!(
            "expert_gguf_gemm: xq {:?}/{:?} ≠ {want_xq:?} U8（q8_1）",
            xs, xq.dtype
        ));
    }
    if entries == 0 || rows == 0 || slots == 0 {
        return bad("expert_gguf_gemm: slots/entries/rows 必须 > 0".into());
    }
    if out_off + rows > out_ld {
        return bad(format!(
            "expert_gguf_gemm: 输出窗 {out_off}+{rows} 越过 out_ld {out_ld}"
        ));
    }
    // `src_row` 缺省 = 占位块（`gsrc=0` 时核内不读；本仓启动参无空指针通道）
    let none = TensorOps::uninit(Dtype::F32, vec![1]);
    let sr = src_row.unwrap_or(&none);
    TensorOps::call(SemanticKernel::GgufExpertGemm)
        .arg(bank)
        .arg(xq)
        .arg(off)
        .arg(sr)
        .arg_i32(slots as i32)
        .arg_i32(entries as i32)
        .arg_i32(rows as i32)
        .arg_i32(k as i32)
        .arg_i32(k_padded as i32)
        .arg_i32(out_off as i32)
        .arg_i32(out_ld as i32)
        .arg_i32(src_row.map_or(0, |_| 1))
        .aux(&[ty.code() as usize, slots, rows])
        .with_shape(Dtype::F16, vec![entries, out_ld])
}

/// **`off[]` → `route[]`**（entry→槽号；2026-12-16 M5-g）。
///
/// 为什么要有：`disp` 档的槽号是**每个 CTA 自己**用 `off[]` 二分出来的（n=256 ⇒
/// 8 次依赖的 L2 读）。down 档 grid = (rows/4, entries) = 16384 个 CTA ⇒ 这段串行
/// 前奏与实测差同量级（engine 56 µs vs 冷台子 `entry` 36 µs，entries=32）。
/// 一发 1 CTA 写出 `route` 后，GEMM 走 `entry` 档（一次 load）。
pub fn moe_route_from_off(off: &TensorOps, entries: usize, slots: usize) -> TensorOps {
    TensorOps::call(SemanticKernel::GgufRouteFromOff)
        .arg(off)
        .arg_i32(slots as i32) // 签名标量 n（off 的长度-1）
        .arg_i32(entries as i32)
        .aux(&[entries, slots])
        .with_shape(Dtype::F32, vec![entries])
}

/// **两行/流水档**（2026-12-16 M5-k）：一个 warp 同时算**相邻两行**（同一专家、
/// 同一激活行）⇒ 权重读变 2× 连续。只对**短行**净赚，调用方按
/// `EXPERT_ENTRY2_MAX_ROW_BYTES` 选（台子冷档：down 288 B/行 −8%、IQ4_XS@k512 −14%；
/// 长行 1088 B/行 +3% ⇒ 回退单行档）。
#[allow(clippy::too_many_arguments)]
pub fn expert_gguf_gemm_entry2(
    bank: &TensorOps,
    ty: crate::formats::gguf::GgmlTy,
    route: &TensorOps,
    src_row: Option<&TensorOps>,
    xq: &TensorOps,
    entries: usize,
    rows: usize,
    k: usize,
    k_padded: usize,
    out_off: usize,
    out_ld: usize,
) -> TensorOps {
    let bad = |detail: String| TensorOps::poisoned(Dtype::F16, vec![entries, out_ld], detail);
    let (be, bb) = ty.block();
    let row_bytes = k / be * bb;
    let bs = bank.shape();
    if bs.len() != 2 || bs[1] != row_bytes || bank.dtype != Dtype::U8 || !bs[0].is_multiple_of(rows) {
        return bad(format!(
            "expert_gguf_gemm_entry2: bank {bs:?}/{:?} ≠ [slots·{rows}, {row_bytes}] U8",
            bank.dtype
        ));
    }
    if route.shape() != [entries] || route.dtype() != Dtype::F32 {
        return bad(format!(
            "expert_gguf_gemm_entry2: route {:?}/{:?} 必须是 [{entries}] F32",
            route.shape(),
            route.dtype()
        ));
    }
    let xs = xq.shape();
    let xq_row_bytes = k_padded / 32 * 36;
    if xs.len() != 2 || xs[1] != xq_row_bytes || xs[0] == 0 || xs[0] > entries {
        return bad(format!(
            "expert_gguf_gemm_entry2: xq {xs:?} 需 [≤{entries}, {xq_row_bytes}]"
        ));
    }
    if src_row.is_none() && xs[0] != entries {
        return bad(format!(
            "expert_gguf_gemm_entry2: 无 src_row 时 xq 行数必须 = entries（得 {} ≠ {entries}）",
            xs[0]
        ));
    }
    let none = TensorOps::uninit(Dtype::F32, vec![1]);
    let sr = src_row.unwrap_or(&none);
    TensorOps::call(SemanticKernel::GgufExpertGemmEntry2)
        .arg(bank)
        .arg(xq)
        .arg(route)
        .arg(sr)
        .arg_i32(entries as i32)
        .arg_i32(rows as i32)
        .arg_i32(k as i32)
        .arg_i32(k_padded as i32)
        .arg_i32(out_off as i32)
        .arg_i32(out_ld as i32)
        .arg_i32(src_row.map_or(0, |_| 1))
        .aux(&[ty.code() as usize, entries, rows])
        .with_shape(Dtype::F16, vec![entries, out_ld])
}

/// **GGUF 专家 GEMM · per-entry 档**（decode）：每条 entry 读自己的槽号（`route`）。
///
/// 与 [`expert_gguf_gemm`] 的差别只有网格：grouped 档 `grid.y = 槽数`（Qwen4=256，
/// decode 一步只有 8 条 entry ⇒ 96% 的空 CTA），本档 `grid.y = entries`。
/// 全驻留档 `slot == expert`，故 `route` 直接喂路由 id。
#[allow(clippy::too_many_arguments)]
pub fn expert_gguf_gemm_entry(
    bank: &TensorOps,
    ty: crate::formats::gguf::GgmlTy,
    route: &TensorOps,
    src_row: Option<&TensorOps>,
    xq: &TensorOps,
    entries: usize,
    rows: usize,
    k: usize,
    k_padded: usize,
    out_off: usize,
    out_ld: usize,
) -> TensorOps {
    let bad = |detail: String| TensorOps::poisoned(Dtype::F16, vec![entries, out_ld], detail);
    let (be, bb) = ty.block();
    let row_bytes = k / be * bb;
    let bs = bank.shape();
    if bs.len() != 2 || bs[1] != row_bytes || bank.dtype != Dtype::U8 || !bs[0].is_multiple_of(rows) {
        return bad(format!(
            "expert_gguf_gemm_entry: bank {bs:?}/{:?} ≠ [slots·{rows}, {row_bytes}] U8",
            bank.dtype
        ));
    }
    if route.shape() != [entries] || route.dtype() != Dtype::F32 {
        return bad(format!(
            "expert_gguf_gemm_entry: route {:?}/{:?} 必须是 [{entries}] F32",
            route.shape(),
            route.dtype()
        ));
    }
    // **xq 行数可以少于 entries**（带 `src_row` 时按 entry gather 同一 token 行；
    // 与 `disp` 档同口径 —— M5-g 把 down 档从 disp 切到 entry 后需要这条）
    let xs = xq.shape();
    let xq_row_bytes = k_padded / 32 * 36;
    if xs.len() != 2 || xs[1] != xq_row_bytes || xs[0] == 0 || xs[0] > entries {
        return bad(format!(
            "expert_gguf_gemm_entry: xq {xs:?} 需 [{n}≤{entries}, {xq_row_bytes}]",
            n = xs.first().copied().unwrap_or(0)
        ));
    }
    if src_row.is_none() && xs[0] != entries {
        return bad(format!(
            "expert_gguf_gemm_entry: 无 src_row 时 xq 行数必须 = entries（得 {} ≠ {entries}）",
            xs[0]
        ));
    }
    let none = TensorOps::uninit(Dtype::F32, vec![1]);
    let sr = src_row.unwrap_or(&none);
    TensorOps::call(SemanticKernel::GgufExpertGemmEntry)
        .arg(bank)
        .arg(xq)
        .arg(route)
        .arg(sr)
        .arg_i32(entries as i32)
        .arg_i32(rows as i32)
        .arg_i32(k as i32)
        .arg_i32(k_padded as i32)
        .arg_i32(out_off as i32)
        .arg_i32(out_ld as i32)
        .arg_i32(src_row.map_or(0, |_| 1))
        .aux(&[ty.code() as usize, entries, rows])
        .with_shape(Dtype::F16, vec![entries, out_ld])
}

/// **GGUF 专家 GEMM · dispatch 序 per-entry 档**（2026-12-13 W1；生产档）。
///
/// 参数表与 [`expert_gguf_gemm`] **完全同形**（`off[]` 就是槽区间前缀和），
/// 差别只有两处：
/// - 网格：`grid.y = entries`（不是槽数 256）—— 台子实测 production 形状
///   entries=8 时 gate/up 28.4→7.7 µs、down 99.7→10.4 µs；
/// - 核内槽号：`upper_bound(off, entry) - 1`，因此**不需要** dispatch 序的
///   `route` 张量，也就没有"原始路由序当槽号用"那类错位风险。
///
/// 输出语义与 grouped 档**逐位相同**：行 = dispatch 序 entry，列 = out 段。
#[allow(clippy::too_many_arguments)]
pub fn expert_gguf_gemm_disp(
    bank: &TensorOps,
    ty: crate::formats::gguf::GgmlTy,
    off: &TensorOps,
    src_row: Option<&TensorOps>,
    xq: &TensorOps,
    entries: usize,
    // q8_1 激活的**行数**：`src_row` 在场时 A 行 = `src_row[entry]` ⇒ 只需
    // `t` 行（decode t=1 就 1 行；2026-12-13 W16）；不在场时必须 = entries。
    xq_rows: usize,
    rows: usize,
    k: usize,
    k_padded: usize,
    slots: usize,
    out_off: usize,
    out_ld: usize,
) -> TensorOps {
    let bad = |detail: String| TensorOps::poisoned(Dtype::F16, vec![entries, out_ld], detail);
    let (be, bb) = ty.block();
    let row_bytes = k / be * bb;
    let bs = bank.shape();
    if bs.len() != 2 || bs[1] != row_bytes || bank.dtype != Dtype::U8 || !bs[0].is_multiple_of(rows) {
        return bad(format!(
            "expert_gguf_gemm_disp: bank {bs:?}/{:?} ≠ [slots·{rows}, {row_bytes}] U8",
            bank.dtype
        ));
    }
    if off.shape() != [slots + 1] || off.dtype() != Dtype::F32 {
        return bad(format!(
            "expert_gguf_gemm_disp: off {:?}/{:?} 必须是 [{}] F32",
            off.shape(),
            off.dtype(),
            slots + 1
        ));
    }
    if entries == 0 || rows == 0 || slots == 0 {
        return bad("expert_gguf_gemm_disp: slots/entries/rows 必须 > 0".into());
    }
    if out_off + rows > out_ld {
        return bad(format!(
            "expert_gguf_gemm_disp: 输出窗 {out_off}+{rows} 越过 out_ld {out_ld}"
        ));
    }
    let xs = xq.shape();
    let want_xq = [xq_rows, k_padded / 32 * 36];
    if xs != want_xq || xq.dtype != Dtype::U8 {
        return bad(format!(
            "expert_gguf_gemm_disp: xq {xs:?}/{:?} ≠ {want_xq:?} U8（q8_1；src_row 在场时可只给 t 行）",
            xq.dtype
        ));
    }
    if src_row.is_none() && xq_rows != entries {
        return bad(format!(
            "expert_gguf_gemm_disp: 无 src_row 时 xq_rows 必须 = entries（得 {xq_rows} ≠ {entries}）"
        ));
    }
    if xq_rows == 0 || xq_rows > entries {
        return bad(format!(
            "expert_gguf_gemm_disp: xq_rows 需 ∈ [1, entries]（得 {xq_rows}, entries={entries}）"
        ));
    }
    let none = TensorOps::uninit(Dtype::F32, vec![1]);
    let sr = src_row.unwrap_or(&none);
    TensorOps::call(SemanticKernel::GgufExpertGemmDisp)
        .arg(bank)
        .arg(xq)
        .arg(off)
        .arg(sr)
        .arg_i32(slots as i32)
        .arg_i32(entries as i32)
        .arg_i32(rows as i32)
        .arg_i32(k as i32)
        .arg_i32(k_padded as i32)
        .arg_i32(out_off as i32)
        .arg_i32(out_ld as i32)
        .arg_i32(src_row.map_or(0, |_| 1))
        // aux = [型码, **entries**, rows]（网格第二维 = entries；driver 只读这两个）
        .aux(&[ty.code() as usize, entries, rows])
        .with_shape(Dtype::F16, vec![entries, out_ld])
}

/// **gate|up 一发的 route 档**（2026-12-16 M5-i）：与 [`expert_gguf_gemm_gu_disp`]
/// **同几何、同门、同输出**，只把「entry→槽号」的来源从「每 CTA 二分 `off[]`」
/// 换成「一次读 `route[entry]`」（route 由 [`moe_route_from_off`] 一发算出）。
///
/// 依据（`gguf_expert_bench` 冷权重 + nsys）：生产形状 entries=32 时 engine 的
/// `gu_disp` 40.6 µs/层，而冷 `entry` 档 28.5 ⇒ 二分是纯浪费。
#[allow(clippy::too_many_arguments)]
pub fn expert_gguf_gemm_gu_entry(
    gate: &TensorOps,
    up: &TensorOps,
    ty: crate::formats::gguf::GgmlTy,
    route: &TensorOps,
    src_row: Option<&TensorOps>,
    xq: &TensorOps,
    entries: usize,
    xq_rows: usize,
    rows: usize,
    k: usize,
    k_padded: usize,
    slots: usize,
) -> TensorOps {
    let bad =
        |detail: String| TensorOps::poisoned(Dtype::U8, vec![entries, rows / 32 * 36], detail);
    let (be, bb) = ty.block();
    let row_bytes = k / be * bb;
    let want_bank = [slots * rows, row_bytes];
    for (name, bank) in [("gate", gate), ("up", up)] {
        let bs = bank.shape();
        if bs.len() != 2 || bs[1] != row_bytes || bank.dtype != Dtype::U8 || bs[0] % rows != 0 {
            return bad(format!(
                "expert_gguf_gemm_gu_entry: {name} bank {bs:?}/{:?} ≠ [slots·{rows}, {row_bytes}] U8",
                bank.dtype
            ));
        }
    }
    if gate.shape() != want_bank || up.shape() != want_bank {
        return bad("expert_gguf_gemm_gu_entry: gate/up bank 几何必须相同".into());
    }
    // route 版：`route[entries]`（entry→槽号），不是 `off[slots+1]`
    if route.shape() != [entries] || route.dtype() != Dtype::F32 {
        return bad(format!(
            "expert_gguf_gemm_gu_entry: route {:?}/{:?} 必须是 [{entries}] F32",
            route.shape(),
            route.dtype()
        ));
    }
    if entries == 0 || rows == 0 || slots == 0 {
        return bad("expert_gguf_gemm_gu_entry: slots/entries/rows 必须 > 0".into());
    }
    if !rows.is_multiple_of(32) {
        return bad(format!(
            "expert_gguf_gemm_gu_entry: rows={rows} 必须 32 的倍数（一个 CTA = 一个 q8_1 块）"
        ));
    }
    let xs = xq.shape();
    let want_xq = [xq_rows, k_padded / 32 * 36];
    if xs != want_xq || xq.dtype != Dtype::U8 {
        return bad(format!(
            "expert_gguf_gemm_gu_entry: xq {xs:?}/{:?} ≠ {want_xq:?} U8",
            xq.dtype
        ));
    }
    if src_row.is_none() && xq_rows != entries {
        return bad(format!(
            "expert_gguf_gemm_gu_entry: 无 src_row 时 xq_rows 必须 = entries（得 {xq_rows}）"
        ));
    }
    if xq_rows == 0 || xq_rows > entries {
        return bad(format!(
            "expert_gguf_gemm_gu_entry: xq_rows 需 ∈ [1, entries]（得 {xq_rows}, entries={entries}）"
        ));
    }
    let none = TensorOps::uninit(Dtype::F32, vec![1]);
    let sr = src_row.unwrap_or(&none);
    TensorOps::call(SemanticKernel::GgufExpertGemmGuEntry)
        .arg(gate)
        .arg(up)
        .arg(xq)
        .arg(route)
        .arg(sr)
        .arg_i32(slots as i32)
        .arg_i32(entries as i32)
        .arg_i32(rows as i32)
        .arg_i32(k as i32)
        .arg_i32(k_padded as i32)
        .arg_i32(src_row.map_or(0, |_| 1))
        .aux(&[ty.code() as usize, entries, rows])
        .with_shape(Dtype::U8, vec![entries, rows / 32 * 36])
}

/// **gate|up 一发（silu + 激活量化烘在内）**（2026-12-13 W23 = 施工单 §40.3-B）。
///
/// 此前每层每步要发 **4 发**：gate MMVQ → up MMVQ → `silu_and_mul` →
/// `quant_act`（gate/up 读同一份 q8_1、后两发只搬 8 KB，成本全是
/// **每发的斜坡+排空**）。本臂把四发合成一发：
///
/// ```text
/// xq (q8_1 of x) ─┬─ gate bank ─┐
///                  └─ up   bank ─┴─ silu⊗ + q8_1 块归约 → xq_out（直接喂 down）
/// ```
///
/// 数值口径：两个 dot **各自**与单发档同累加序（逐位可复现）；act 与
/// `owl_silu_and_mul_f16` 同式同精度落点（f32 中间 → **过一道 f16 舍入**），
/// 量化与 `owl_gguf_quant_act_f16` 同归约树（lane ↔ 块内元素，同 `d`/`sum`）
/// ⇒ 与旧四发路**逐位相同**（门：`gpu_gguf_expert_gu_disp_matches_four_launches`）。
///
/// 前置条件（不具备就由调用方回旧路，不静默改语义）：
/// * `gate_ty == up_ty` 且已实例化（IQ4_XS/Q4_K/Q5_K/Q6_K）
/// * `rows % 32 == 0`（一个 CTA 要吃满一个 q8_1 块）
/// * `disp` 档前提：`entries ≤ slots`（槽号由 `off[]` 二分得出）
#[allow(clippy::too_many_arguments)]
pub fn expert_gguf_gemm_gu_disp(
    gate: &TensorOps,
    up: &TensorOps,
    ty: crate::formats::gguf::GgmlTy,
    off: &TensorOps,
    src_row: Option<&TensorOps>,
    xq: &TensorOps,
    entries: usize,
    xq_rows: usize,
    rows: usize,
    k: usize,
    k_padded: usize,
    slots: usize,
) -> TensorOps {
    let bad =
        |detail: String| TensorOps::poisoned(Dtype::U8, vec![entries, rows / 32 * 36], detail);
    let (be, bb) = ty.block();
    let row_bytes = k / be * bb;
    let want_bank = [slots * rows, row_bytes];
    for (name, bank) in [("gate", gate), ("up", up)] {
        let bs = bank.shape();
        if bs.len() != 2 || bs[1] != row_bytes || bank.dtype != Dtype::U8 || bs[0] % rows != 0 {
            return bad(format!(
                "expert_gguf_gemm_gu_disp: {name} bank {bs:?}/{:?} ≠ [slots·{rows}, {row_bytes}] U8",
                bank.dtype
            ));
        }
    }
    if gate.shape() != want_bank || up.shape() != want_bank {
        return bad("expert_gguf_gemm_gu_disp: gate/up bank 几何必须相同".into());
    }
    if off.shape() != [slots + 1] || off.dtype() != Dtype::F32 {
        return bad(format!(
            "expert_gguf_gemm_gu_disp: off {:?}/{:?} 必须是 [{}] F32",
            off.shape(),
            off.dtype(),
            slots + 1
        ));
    }
    if entries == 0 || rows == 0 || slots == 0 {
        return bad("expert_gguf_gemm_gu_disp: slots/entries/rows 必须 > 0".into());
    }
    if !rows.is_multiple_of(32) {
        return bad(format!(
            "expert_gguf_gemm_gu_disp: rows={rows} 必须 32 的倍数（一个 CTA = 一个 q8_1 块）"
        ));
    }
    let xs = xq.shape();
    let want_xq = [xq_rows, k_padded / 32 * 36];
    if xs != want_xq || xq.dtype != Dtype::U8 {
        return bad(format!(
            "expert_gguf_gemm_gu_disp: xq {xs:?}/{:?} ≠ {want_xq:?} U8",
            xq.dtype
        ));
    }
    if src_row.is_none() && xq_rows != entries {
        return bad(format!(
            "expert_gguf_gemm_gu_disp: 无 src_row 时 xq_rows 必须 = entries（得 {xq_rows} ≠ {entries}）"
        ));
    }
    if xq_rows == 0 || xq_rows > entries {
        return bad(format!(
            "expert_gguf_gemm_gu_disp: xq_rows 需 ∈ [1, entries]（得 {xq_rows}, entries={entries}）"
        ));
    }
    let none = TensorOps::uninit(Dtype::F32, vec![1]);
    let sr = src_row.unwrap_or(&none);
    TensorOps::call(SemanticKernel::GgufExpertGemmGuDisp)
        .arg(gate)
        .arg(up)
        .arg(xq)
        .arg(off)
        .arg(sr)
        .arg_i32(slots as i32)
        .arg_i32(entries as i32)
        .arg_i32(rows as i32)
        .arg_i32(k as i32)
        .arg_i32(k_padded as i32)
        .arg_i32(src_row.map_or(0, |_| 1))
        // aux = [型码, entries, rows]（网格 = (rows/32, entries)）
        .aux(&[ty.code() as usize, entries, rows])
        .with_shape(Dtype::U8, vec![entries, rows / 32 * 36])
}

/// **gate|up 一发是否能用在本题上**（判据单源：型已实例化 + 型相等 + rows 整块）。
///
/// 任何一个不满足 ⇒ 调用方回旧四发路（**不静默改语义**）。
pub fn gu_disp_supported(
    gate_ty: crate::formats::gguf::GgmlTy,
    up_ty: crate::formats::gguf::GgmlTy,
    rows: usize,
) -> bool {
    use crate::formats::gguf::GgmlTy;
    gate_ty == up_ty
        && rows.is_multiple_of(32)
        && rows > 0
        && matches!(
            gate_ty,
            GgmlTy::Iq4Xs | GgmlTy::Q4K | GgmlTy::Q5K | GgmlTy::Q6K
        )
}

/// **GGUF 专家 GEMM · MMA 档**（2026-12-13 W3；prefill 专用）。
///
/// 内核 = `vendor2` 的 `mul_mat_q` **MoE 分支**（`ids_dst` + `expert_bounds`）：
/// 每专家精确行区间、权重槽基址、`grid=(rows/I, m_pad/J, slots)`；
/// 计数不足的 m-tile 在核内早退 ⇒ **不需要 padding**。
///
/// 与 grouped 标量档的差别只有算术：MMA 走 int8 张量核 + q8_1_mmq 激活
/// （`owl_mmq2_quant_q8_1_{d4,ds4}`），⇒ **非逐位**，判据取 MMA 量化噪声量级。
///
/// `bounds` = route 的 `off[]` 取整（int32）；`ids` = dispatch 行恒等表
/// （本仓输出就是 dispatch 序）。
#[allow(clippy::too_many_arguments)]
pub fn expert_gguf_mmq(
    bank: &TensorOps,
    ty: crate::formats::gguf::GgmlTy,
    xq: &TensorOps,
    bounds: &TensorOps,
    ids: &TensorOps,
    entries: usize,
    m_pad: usize,
    rows: usize,
    k: usize,
    slots: usize,
    j: usize,
) -> TensorOps {
    let bad = |detail: String| TensorOps::poisoned(Dtype::F16, vec![entries, rows], detail);
    let (be, bb) = ty.block();
    if !k.is_multiple_of(be) {
        return bad(format!("expert_gguf_mmq: k {k} 不是块宽 {be} 的整倍"));
    }
    let row_bytes = k / be * bb;
    let bs = bank.shape();
    if bs.len() != 2 || bs[1] != row_bytes || bank.dtype != Dtype::U8 || bs[0] != slots * rows {
        return bad(format!(
            "expert_gguf_mmq: bank {bs:?}/{:?} ≠ [{slots}·{rows}, {row_bytes}] U8",
            bank.dtype
        ));
    }
    if bounds.shape() != [slots + 1] || bounds.dtype != Dtype::U32 {
        return bad(format!(
            "expert_gguf_mmq: bounds {:?}/{:?} 必须是 [{}] U32",
            bounds.shape(),
            bounds.dtype,
            slots + 1
        ));
    }
    if ids.shape() != [m_pad] || ids.dtype != Dtype::U32 {
        return bad(format!(
            "expert_gguf_mmq: ids {:?}/{:?} 必须是 [{m_pad}] U32（= m_pad，尾 tile 会读到 entries 之后）",
            ids.shape(),
            ids.dtype
        ));
    }
    use owl_kernels::family::gguf as famg;
    let want_xq = [k / famg::MMQ2_QK, m_pad * famg::MMQ2_Q8_1_BLOCK_BYTES];
    if xq.shape() != want_xq || xq.dtype != Dtype::U8 {
        return bad(format!(
            "expert_gguf_mmq: xq {:?} ≠ {want_xq:?}",
            xq.shape()
        ));
    }
    TensorOps::call(SemanticKernel::GgufExpertMmq)
        .arg(bank)
        .arg(xq)
        .arg(bounds)
        .arg(ids)
        .arg_i32(slots as i32)
        .arg_i32(rows as i32)
        .arg_i32(k as i32)
        .arg_i32(m_pad as i32)
        .aux(&[ty.code() as usize, rows, m_pad, slots, j])
        // 输出按 **m_pad** 行铺（尾 tile 的散射行落在 entries 之后），
        // 只把前 `entries` 行交出去。
        .with_shape(Dtype::F16, vec![m_pad, rows])
        .slice_view(0, vec![entries, rows])
}

/// **GGUF 激活 → q8_1_mmq**（MMQ 布局：`[k/128][m_pad]`，144 B/128 值）。
///
/// DS/D 布局按型：`Q4_K/Q5_K` 要 `ds4`（带 sum 抵消 min 偏移），
/// 其余（`Q8_0/Q6_K/IQ4_XS…`）走 `d4`——与 `linear.rs` 的 dense 臂同判据。
pub fn gguf_quant_act_mmq(
    x: &TensorOps,
    entries: usize,
    m_pad: usize,
    k: usize,
    ty: crate::formats::gguf::GgmlTy,
) -> TensorOps {
    use owl_kernels::family::gguf as famg;
    let kern = match ty {
        crate::formats::gguf::GgmlTy::Q4K | crate::formats::gguf::GgmlTy::Q5K => {
            SemanticKernel::GgufMmq2QuantDs4
        }
        _ => SemanticKernel::GgufMmq2QuantD4,
    };
    TensorOps::call(kern)
        .arg(x)
        .arg_i32(m_pad as i32)
        .arg_i32(entries as i32)
        .arg_i32(k as i32)
        .aux(&[entries, k])
        .with_shape(
            Dtype::U8,
            vec![k / famg::MMQ2_QK, m_pad * famg::MMQ2_Q8_1_BLOCK_BYTES],
        )
}

/// **专家 MMA · 列内循环版**（P7，2026-12-13）：同 ABI/同语义，
/// 但 `grid=(rows/I, 1, slots)` —— 每 CTA 自己循环该专家的 m-tile（`jt`），
/// 空 CTA 归零。与 [`expert_gguf_mmq`] **逐位相同**（同一 tile body、同一顺序）。
#[allow(clippy::too_many_arguments)]
pub fn expert_gguf_mmq_jt(
    bank: &TensorOps,
    ty: crate::formats::gguf::GgmlTy,
    xq: &TensorOps,
    bounds: &TensorOps,
    ids: &TensorOps,
    entries: usize,
    m_pad: usize,
    rows: usize,
    k: usize,
    slots: usize,
    j: usize,
) -> TensorOps {
    let bad = |detail: String| TensorOps::poisoned(Dtype::F16, vec![entries, rows], detail);
    let (be, bb) = ty.block();
    if !k.is_multiple_of(be) {
        return bad(format!("expert_gguf_mmq_jt: k {k} 不是块宽 {be} 的整倍"));
    }
    let row_bytes = k / be * bb;
    let bs = bank.shape();
    if bs.len() != 2 || bs[1] != row_bytes || bank.dtype != Dtype::U8 || bs[0] != slots * rows {
        return bad(format!("expert_gguf_mmq_jt: bank {bs:?} 形状不符"));
    }
    let want_xq = {
        use owl_kernels::family::gguf as famg;
        [k / famg::MMQ2_QK, m_pad * famg::MMQ2_Q8_1_BLOCK_BYTES]
    };
    if xq.shape() != want_xq || xq.dtype != Dtype::U8 {
        return bad(format!(
            "expert_gguf_mmq_jt: xq {:?} ≠ {want_xq:?}",
            xq.shape()
        ));
    }
    if ids.shape() != [m_pad] || ids.dtype != Dtype::U32 {
        return bad(format!("expert_gguf_mmq_jt: ids 必须是 [{m_pad}] U32"));
    }
    TensorOps::call(SemanticKernel::GgufExpertMmqJt)
        .arg(bank)
        .arg(xq)
        .arg(bounds)
        .arg(ids)
        .arg_i32(slots as i32)
        .arg_i32(rows as i32)
        .arg_i32(k as i32)
        .arg_i32(m_pad as i32)
        .aux(&[ty.code() as usize, rows, m_pad, slots, j])
        .with_shape(Dtype::F16, vec![m_pad, rows])
        .slice_view(0, vec![entries, rows])
}

/// **专家 MMA · 多 J 分档版**（P8，2026-12-13）：同 ABI/同语义，但**核内**按本专家
/// 实际行数选列窗 J（72 / 136 / 208）⇒ 热专家的权重块只读一遍（P7 会按 J 重读）。
/// 与 [`expert_gguf_mmq_jt`] **逐位相同**（J 只划分列窗，不改沿 k 的累加序）。
///
/// ⚠️ `m_pad` 必须按**最大档**（`EXPERT_MMQ_JTB_J_MAX`）留足：任意分档的列窗都会
/// 整窗读 J 行 A/ids，尾窗会越过 `entries`（生产调用方用
/// `expert_mmq_m_pad(entries, EXPERT_MMQ_JTB_J_MAX)`）。
#[allow(clippy::too_many_arguments)]
pub fn expert_gguf_mmq_jtb(
    bank: &TensorOps,
    ty: crate::formats::gguf::GgmlTy,
    xq: &TensorOps,
    bounds: &TensorOps,
    ids: &TensorOps,
    entries: usize,
    m_pad: usize,
    rows: usize,
    k: usize,
    slots: usize,
) -> TensorOps {
    let bad = |detail: String| TensorOps::poisoned(Dtype::F16, vec![entries, rows], detail);
    let (be, bb) = ty.block();
    if !k.is_multiple_of(be) {
        return bad(format!("expert_gguf_mmq_jtb: k {k} 不是块宽 {be} 的整倍"));
    }
    let row_bytes = k / be * bb;
    let bs = bank.shape();
    if bs.len() != 2 || bs[1] != row_bytes || bank.dtype != Dtype::U8 || bs[0] != slots * rows {
        return bad(format!("expert_gguf_mmq_jtb: bank {bs:?} 形状不符"));
    }
    let want_xq = {
        use owl_kernels::family::gguf as famg;
        [k / famg::MMQ2_QK, m_pad * famg::MMQ2_Q8_1_BLOCK_BYTES]
    };
    if xq.shape() != want_xq || xq.dtype != Dtype::U8 {
        return bad(format!(
            "expert_gguf_mmq_jtb: xq {:?} ≠ {want_xq:?}",
            xq.shape()
        ));
    }
    if ids.shape() != [m_pad] || ids.dtype != Dtype::U32 {
        return bad(format!("expert_gguf_mmq_jtb: ids 必须是 [{m_pad}] U32"));
    }
    TensorOps::call(SemanticKernel::GgufExpertMmqJtb)
        .arg(bank)
        .arg(xq)
        .arg(bounds)
        .arg(ids)
        .arg_i32(slots as i32)
        .arg_i32(rows as i32)
        .arg_i32(k as i32)
        .arg_i32(m_pad as i32)
        .aux(&[ty.code() as usize, rows, m_pad, slots])
        .with_shape(Dtype::F16, vec![m_pad, rows])
        .slice_view(0, vec![entries, rows])
}

/// **off[]（F32 前缀和）→ int32 边界表**（专家 MMA 用；一步一发）。
pub fn expert_gguf_bounds(off: &TensorOps, slots: usize) -> TensorOps {
    TensorOps::call(SemanticKernel::CastF32U32)
        .arg(off)
        .arg_i32((slots + 1) as i32)
        .aux(&[slots + 1])
        .with_shape(Dtype::U32, vec![slots + 1])
}

/// **dispatch 行恒等表**（`ids_dst`；本仓输出就是 dispatch 序）。
pub fn expert_gguf_ids(entries: usize) -> TensorOps {
    TensorOps::call(SemanticKernel::ArangeU32)
        .arg_i32(entries as i32)
        .aux(&[entries])
        .with_shape(Dtype::U32, vec![entries])
}

/// **GGUF 激活 → q8_1**（专家 GEMM 的喂料手；与稠密臂同一核同一形状口径）。
pub fn gguf_quant_act_f16(x: &TensorOps, entries: usize, k: usize) -> TensorOps {
    TensorOps::call(SemanticKernel::GgufQuantActF16)
        .arg(x)
        .arg_i32(k as i32)
        .arg_i32(k as i32)
        .aux(&[entries, k])
        .with_shape(Dtype::U8, vec![entries, k / 32 * 36])
}

// ============================================================================
// **MoE grouped（bank）入口**（2026-12-04 深夜）
// ============================================================================

/// dispatch 缓冲区里 `off[E+1]` 的形状（`experts + 1`）。
pub fn expert_offsets_len(experts: usize) -> usize {
    experts + 1
}

#[allow(clippy::too_many_arguments)] // 显式参数按契约展开
fn bank_check(
    xe: &TensorOps,
    off: &TensorOps,
    w: &TensorOps,
    scale: &TensorOps,
    n: usize,
    rows: usize,
    cols: usize,
    experts: usize,
    what: &str,
) -> Option<String> {
    if experts == 0 || rows == 0 || cols == 0 || n == 0 {
        return Some(format!("{what}: n/rows/cols/E 必须 > 0"));
    }
    if !cols.is_multiple_of(F8_SCALE_BLOCK) || !rows.is_multiple_of(F8_SCALE_BLOCK) {
        return Some(format!(
            "{what}: cols {cols} 与 rows {rows} 都必须是 {F8_SCALE_BLOCK} 的整倍（scale 网格）"
        ));
    }
    if xe.dtype != Dtype::F16 {
        return Some(format!("{what}: xe 必须是 F16，得到 {:?}", xe.dtype));
    }
    if xe.shape() != [n, cols] {
        return Some(format!("{what}: xe {:?} ≠ [{n},{cols}]", xe.shape()));
    }
    if off.dtype != Dtype::F32 || off.shape() != [expert_offsets_len(experts)] {
        return Some(format!(
            "{what}: off {:?}/{:?} ≠ [{experts}+1] F32",
            off.shape(),
            off.dtype
        ));
    }
    if w.dtype != Dtype::F8E4M3 || w.shape() != [experts * rows, cols] {
        return Some(format!(
            "{what}: w {:?}/{:?} ≠ [{}×{rows},{cols}] F8E4M3",
            w.shape(),
            w.dtype,
            experts
        ));
    }
    let want_scale = [experts * rows / F8_SCALE_BLOCK, cols / F8_SCALE_BLOCK];
    if scale.dtype != Dtype::F32 || scale.shape() != want_scale {
        return Some(format!(
            "{what}: scale {:?}/{:?} ≠ {want_scale:?} F32",
            scale.shape(),
            scale.dtype
        ));
    }
    None
}

/// **MoE grouped expert GEMM**（prefill 形态）：
/// `ye[n, rows] = xe[n, cols] · bank[e, rows, cols]ᵀ`，e 由 `off` 在设备上分组。
///
/// `bank` 是 `[E·rows, cols]` 的 e4m3 连续块（每 expert `rows` 行），
/// `scale` 是 `[E·rows/128, cols/128]`；token 段由 `off[e]..off[e+1]` 给。
#[allow(clippy::too_many_arguments)] // 显式参数按契约展开
pub fn moe_expert_gemm(
    xe: &TensorOps,
    off: &TensorOps,
    w: &TensorOps,
    scale: &TensorOps,
    n: usize,
    rows: usize,
    cols: usize,
    experts: usize,
) -> TensorOps {
    let bad = |detail: String| TensorOps::poisoned(Dtype::F16, vec![n, rows], detail);
    if let Some(e) = bank_check(xe, off, w, scale, n, rows, cols, experts, "moe_expert_gemm") {
        return bad(e);
    }
    TensorOps::call(SemanticKernel::MoeExpertGemmF8wF16)
        .arg(xe)
        .arg(off)
        .arg(w)
        .arg(scale)
        .arg_i32(n as i32)
        .arg_i32(rows as i32)
        .arg_i32(cols as i32)
        .arg_i32((cols / F8_SCALE_BLOCK) as i32)
        .arg_i32(experts as i32)
        .aux(&[n, rows, cols, experts])
        .with_shape(Dtype::F16, vec![n, rows])
}

/// **MoE grouped expert W4A16 GEMM**（AWQ-INT4 g32；prefill 形态）：
/// `ye[n, rows] = xe[n, cols] · bank[e, rows, cols]ᵀ`，e 由 `off` 在设备上分组。
///
/// - `w`：`[E·rows, cols/2]` **U8** nibble（LSB = 偶数列；文件里是 `q-8`
///   的 int4 补码，核内 `^8` 还原）；
/// - `scale`：`[E·rows, cols/32]` **BF16**；
/// - `zp`：`[E·ceil(rows/8), cols/32]` **U32**（每 word 沿 out 压 8 个 int4）。
#[allow(clippy::too_many_arguments)]
pub fn moe_expert_gemm_w4a16(
    xe: &TensorOps,
    off: &TensorOps,
    w: &TensorOps,
    scale: &TensorOps,
    zp: &TensorOps,
    n: usize,
    rows: usize,
    cols: usize,
    experts: usize,
) -> TensorOps {
    gemm_w4a16_impl(
        None,
        None,
        xe,
        off,
        w,
        scale,
        zp,
        &no_row_map(),
        &no_src_row(),
        false,
        false,
        n,
        rows,
        cols,
        experts,
        false,
    )
}

/// **收尾散射档**（刀 A）：`dst` = entry 序的 `[n, rows]` 输出块，
/// `row_map[row]` = 该 dispatch 行落在哪个 entry（`dispatch` 写的 `inv`）。
/// ⇒ 省掉 `unpermute` 一发（及它的一遍 30 MB 级搬运）。
#[allow(clippy::too_many_arguments)]
pub fn moe_expert_gemm_w4a16_scatter(
    dst: &TensorOps,
    xe: &TensorOps,
    off: &TensorOps,
    w: &TensorOps,
    scale: &TensorOps,
    zp: &TensorOps,
    row_map: &TensorOps,
    src_row: &TensorOps,
    gsrc: bool,
    n: usize,
    rows: usize,
    cols: usize,
    experts: usize,
) -> TensorOps {
    gemm_w4a16_impl(
        Some(dst),
        None,
        xe,
        off,
        w,
        scale,
        zp,
        row_map,
        src_row,
        true,
        gsrc,
        n,
        rows,
        cols,
        experts,
        false,
    )
}

/// **A 行来源档**（刀 A；非散射）：`x[src_row[m]]` 当 A 行 —— 把 `gather`
/// 折进 GEMM（省一发核 + 一个 [n,H] 打包缓冲）。`src_row` = `disp` 的
/// token 段（F32 [n]，整数语义）。
#[allow(clippy::too_many_arguments)]
pub fn moe_expert_gemm_w4a16_gsrc(
    xe: &TensorOps,
    off: &TensorOps,
    w: &TensorOps,
    scale: &TensorOps,
    zp: &TensorOps,
    src_row: &TensorOps,
    n: usize,
    rows: usize,
    cols: usize,
    experts: usize,
) -> TensorOps {
    gemm_w4a16_impl(
        None,
        None,
        xe,
        off,
        w,
        scale,
        zp,
        &no_row_map(),
        src_row,
        false,
        true,
        n,
        rows,
        cols,
        experts,
        false,
    )
}

/// "没有行映射"的占位块（4 字节；`scatter=false` 时核内不读它）。
///
/// 为什么不传 `nullptr`：启动参只能是块句柄（`Arg::Block`），没有空指针通道。
pub fn no_row_map() -> TensorOps {
    TensorOps::uninit(Dtype::U32, vec![1])
}

/// 同上，但 dtype = F32（`src_row` 槽的线格式契约是 F32）。
pub fn no_src_row() -> TensorOps {
    TensorOps::uninit(Dtype::F32, vec![1])
}

/// 同上（`expert_ids` 占位；**必须是独立节点** —— 传 `off` 会与既有父张量重复，
/// 触发 `lower_kernel` 的「T 槽 != 父依赖」断言，2026-12-12 实测踩过）。
pub fn no_ids() -> TensorOps {
    TensorOps::uninit(Dtype::F32, vec![1])
}

#[allow(clippy::too_many_arguments)]
fn gemm_w4a16_impl(
    dst: Option<&TensorOps>,
    ids: Option<&TensorOps>,
    xe: &TensorOps,
    off: &TensorOps,
    w: &TensorOps,
    scale: &TensorOps,
    zp: &TensorOps,
    row_map: &TensorOps,
    src_row: &TensorOps,
    scatter: bool,
    gsrc: bool,
    n: usize,
    rows: usize,
    cols: usize,
    experts: usize,
    use_ids: bool,
) -> TensorOps {
    let _ = ids; // ids 走 src_row 通道（use_ids 档）
    let bad = |detail: String| TensorOps::poisoned(Dtype::F16, vec![n, rows], detail);
    if w.dtype != Dtype::U8 {
        return bad(format!(
            "moe_expert_gemm_w4a16: w 必须是 U8 nibble，得到 {:?}",
            w.dtype
        ));
    }
    if scale.dtype != Dtype::BF16 {
        return bad(format!(
            "moe_expert_gemm_w4a16: scale 必须是 BF16，得到 {:?}",
            scale.dtype
        ));
    }
    if zp.dtype != Dtype::U32 {
        return bad(format!(
            "moe_expert_gemm_w4a16: zp 必须是 U32，得到 {:?}",
            zp.dtype
        ));
    }
    if !cols.is_multiple_of(32) || !rows.is_multiple_of(8) {
        return bad(format!(
            "moe_expert_gemm_w4a16: cols % 32 与 rows % 8 必须为 0，得 {cols}/{rows}"
        ));
    }
    let groups = cols / 32;
    let want_w = [experts * rows, cols / 2];
    let want_s = [experts * rows, groups];
    let want_z = [experts * rows.div_ceil(8), groups];
    if w.shape() != want_w {
        return bad(format!(
            "moe_expert_gemm_w4a16: w {:?} ≠ {want_w:?}",
            w.shape()
        ));
    }
    if scale.shape() != want_s {
        return bad(format!(
            "moe_expert_gemm_w4a16: scale {:?} ≠ {want_s:?}",
            scale.shape()
        ));
    }
    if zp.shape() != want_z {
        return bad(format!(
            "moe_expert_gemm_w4a16: zp {:?} ≠ {want_z:?}",
            zp.shape()
        ));
    }
    // A 侧：`gsrc` 档 xe 是**未打包的激活**（末维 = cols，行数任意），
    // 否则必须是已 gather 的 `[n, cols]`。
    if gsrc {
        if src_row.dtype != Dtype::F32 || src_row.shape().len() != 1 {
            return bad(format!(
                "moe_expert_gemm_w4a16: src_row 必须是 F32 [n]，得到 {:?} {:?}",
                src_row.dtype,
                src_row.shape()
            ));
        }
        if xe.shape().last().copied() != Some(cols) {
            return bad(format!(
                "moe_expert_gemm_w4a16: gsrc 档 xe {:?} 末维 ≠ {cols}",
                xe.shape()
            ));
        }
    } else if xe.shape() != [n, cols] {
        return bad(format!(
            "moe_expert_gemm_w4a16: xe {:?} ≠ [{n}, {cols}]",
            xe.shape()
        ));
    }
    if row_map.dtype != Dtype::U32 {
        return bad(format!(
            "moe_expert_gemm_w4a16: row_map 必须是 U32，得到 {:?}",
            row_map.dtype
        ));
    }
    if scatter && row_map.shape() != [n] {
        return bad(format!(
            "moe_expert_gemm_w4a16: scatter 档 row_map 必须是 [{}]，得到 {:?}",
            n,
            row_map.shape()
        ));
    }
    if let Some(d) = dst {
        if d.dtype != Dtype::F16 || d.shape() != [n, rows] {
            return bad(format!(
                "moe_expert_gemm_w4a16: dst 必须是 F16 [{n}, {rows}]，得到 {:?} {:?}",
                d.dtype,
                d.shape()
            ));
        }
    }
    // v2（2026-12-08）：单级 smem（BK=256 = 每行整 cache line）+ 寄存器预取 + A 8 行别名；
    // 单元基准（rows=2048/cols=512，T=5、D=34）46.3 → 30.6 µs，逐位同 v1（含 scatter/gather 两臂）。
    // 形状不合（cols 非 256 倍数等）走 v1。
    //
    // **ids 作业表（scatter_mode=2）只在 v2 核里实现**（2026-12-17 复核）：
    // v1 把最后一参当**布尔** scatter 用（`scatter ? row_map : nullptr`），
    // 传 2 会被当成 true ⇒ 拿占位 `no_row_map()` 当输出行映射写坏输出
    // （实测：AWQ I=128（非 256 倍数 ⇒ v1）+ verify t=3，down 输出只剩一行）。
    // 几何不满足 v2 ⇒ 退回普通 grouped 档（不传 ids）。
    let v2_ok = cols.is_multiple_of(256) && groups.is_multiple_of(8) && rows.is_multiple_of(32);
    let k = if v2_ok {
        SemanticKernel::MoeExpertGemmW4a16V2F16
    } else {
        SemanticKernel::MoeExpertGemmW4a16F16
    };
    let ids_ok = use_ids && v2_ok;
    let ph_ids = no_ids();
    let _ids_t = ids.unwrap_or(&ph_ids);
    let node = match dst {
        Some(d) => TensorOps::call_dst(d, k),
        None => TensorOps::call(k),
    };
    node.arg(xe)
        .arg(off)
        .arg(w)
        .arg(scale)
        .arg(zp)
        .arg_i32(n as i32)
        .arg_i32(rows as i32)
        .arg_i32(cols as i32)
        .arg_i32(groups as i32)
        .arg_i32(experts as i32)
        .arg(row_map)
        .arg(src_row)
        // scatter 走三态：0=不散射 / 1=散射（row_map）/ 2=ids 作业表（src_row 承载 ids）
        .arg_i32(if ids_ok { 2 } else { i32::from(scatter) })
        .arg_i32(i32::from(gsrc))
        .aux(&[n, rows, cols, groups, experts, usize::from(ids_ok)])
        .with_shape(Dtype::F16, vec![n, rows])
}

/// **MoE down（带 ids 作业表）**：与 [`moe_expert_gemm_w4a16`] 同一算术，
/// 只多一条 `expert_ids`——decode/verify 时 grid.y 收到 entries 数、
/// 核内 `ex = ids[blockIdx.y]`（见 roadmap §18.8；台子实测 t=3 −16%）。
#[allow(clippy::too_many_arguments)]
pub fn moe_expert_gemm_w4a16_ids(
    xe: &TensorOps,
    off: &TensorOps,
    w: &TensorOps,
    scale: &TensorOps,
    zp: &TensorOps,
    ids: &TensorOps,
    n: usize,
    rows: usize,
    cols: usize,
    experts: usize,
) -> TensorOps {
    gemm_w4a16_impl(
        None,
        None,
        xe,
        off,
        w,
        scale,
        zp,
        &no_row_map(),
        ids,
        false,
        false,
        n,
        rows,
        cols,
        experts,
        true,
    )
}

/// **MoE grouped expert W4A16 GEMM —— 两波档**（刀 B；2026-12-06）：
/// `ye[n, rows] = xe[n, cols] · bank[slot_map[y], rows, cols]ᵀ`，行区间由
/// `bounds[2y]..bounds[2y+1]` **逐波给出**（槽可以不相邻）。
///
/// 与 [`moe_expert_gemm_w4a16`] **同一 tile body、同一算术**（逐位一致），
/// 差别只在寻址：那个核按 `off[e]` 前缀和铺满全部槽，这个核按波表挑槽。
/// 用途 = 命中波（权重已在 VRAM）先算、缺失波等 copy 完再算 —— 两波各自
/// 一次发射，中间夹一条 `LaunchJoin`。
///
/// `slots` = 槽数 K（`bounds`/`slot_map` 的长度；map 核的 grid.y 恒取 K，
/// 波尾的空区间由 `owl_moe_wave_split` 清零保证早退）。
#[allow(clippy::too_many_arguments)]
pub fn moe_expert_gemm_w4a16_map(
    xe: &TensorOps,
    bounds: &TensorOps,
    w: &TensorOps,
    scale: &TensorOps,
    zp: &TensorOps,
    slot_map: &TensorOps,
    n: usize,
    rows: usize,
    cols: usize,
    slots: usize,
) -> TensorOps {
    gemm_map_node(
        xe,
        bounds,
        w,
        scale,
        zp,
        slot_map,
        None,
        &no_row_map(),
        &no_src_row(),
        false,
        false,
        n,
        rows,
        cols,
        slots,
    )
}

/// 同 [`moe_expert_gemm_w4a16_map`],但**写入既有块** `dst`(节点值 = 同块别名)。
///
/// 用途 = 两波 GEMM 写**同一张** `ye`:两波的 dispatch 行互不相交,各写各的
/// 行区间 ⇒ 下游 combine 一次读完(不必两波拼缓冲)。
#[allow(clippy::too_many_arguments)]
pub fn moe_expert_gemm_w4a16_map_dst(
    dst: &TensorOps,
    xe: &TensorOps,
    bounds: &TensorOps,
    w: &TensorOps,
    scale: &TensorOps,
    zp: &TensorOps,
    slot_map: &TensorOps,
    row_map: &TensorOps,
    src_row: &TensorOps,
    scatter: bool,
    gsrc: bool,
    n: usize,
    rows: usize,
    cols: usize,
    slots: usize,
) -> TensorOps {
    gemm_map_node(
        xe,
        bounds,
        w,
        scale,
        zp,
        slot_map,
        Some(dst),
        row_map,
        src_row,
        scatter,
        gsrc,
        n,
        rows,
        cols,
        slots,
    )
}

#[allow(clippy::too_many_arguments)]
fn gemm_map_node(
    xe: &TensorOps,
    bounds: &TensorOps,
    w: &TensorOps,
    scale: &TensorOps,
    zp: &TensorOps,
    slot_map: &TensorOps,
    dst: Option<&TensorOps>,
    row_map: &TensorOps,
    src_row: &TensorOps,
    scatter: bool,
    gsrc: bool,
    n: usize,
    rows: usize,
    cols: usize,
    slots: usize,
) -> TensorOps {
    let bad = |detail: String| TensorOps::poisoned(Dtype::F16, vec![n, rows], detail);
    if slots == 0 || rows < 8 || !rows.is_multiple_of(8) || !cols.is_multiple_of(32) {
        return bad(format!(
            "moe_expert_gemm_w4a16_map: 需要 slots>=1、rows%8==0 且 rows>=8、cols%32==0，得 slots={slots} rows={rows} cols={cols}"
        ));
    }
    if w.dtype != Dtype::U8 || scale.dtype != Dtype::BF16 || zp.dtype != Dtype::U32 {
        return bad(format!(
            "moe_expert_gemm_w4a16_map: bank dtype 必须是 U8/BF16/U32，得到 {:?}/{:?}/{:?}",
            w.dtype, scale.dtype, zp.dtype
        ));
    }
    if bounds.dtype != Dtype::F32 || bounds.shape() != [2 * slots] {
        return bad(format!(
            "moe_expert_gemm_w4a16_map: bounds 必须是 F32 [{}]，得到 {:?} {:?}",
            2 * slots,
            bounds.dtype,
            bounds.shape()
        ));
    }
    if slot_map.dtype != Dtype::U32 || slot_map.shape() != [slots] {
        return bad(format!(
            "moe_expert_gemm_w4a16_map: slot_map 必须是 U32 [{slots}]，得到 {:?} {:?}",
            slot_map.dtype,
            slot_map.shape()
        ));
    }
    let groups = cols / 32;
    let want_w = [slots * rows, cols / 2];
    let want_s = [slots * rows, groups];
    let want_z = [slots * rows.div_ceil(8), groups];
    if w.shape() != want_w || scale.shape() != want_s || zp.shape() != want_z {
        return bad(format!(
            "moe_expert_gemm_w4a16_map: 槽 bank 形状不符（w {:?}/{want_w:?}, s {:?}/{want_s:?}, zp {:?}/{want_z:?}）",
            w.shape(),
            scale.shape(),
            zp.shape()
        ));
    }
    if xe.dtype != Dtype::F16 || xe.shape().last().copied() != Some(cols) {
        return bad(format!(
            "moe_expert_gemm_w4a16_map: xe 必须是 F16（末维 = cols {cols}），得到 {:?} {:?}",
            xe.dtype,
            xe.shape()
        ));
    }
    let node = match dst {
        Some(d) => TensorOps::call_dst(d, SemanticKernel::MoeExpertGemmW4a16MapF16),
        None => TensorOps::call(SemanticKernel::MoeExpertGemmW4a16MapF16),
    };
    if row_map.dtype != Dtype::U32 {
        return bad(format!(
            "moe_expert_gemm_w4a16_map: row_map 必须是 U32，得到 {:?}",
            row_map.dtype
        ));
    }
    node.arg(xe)
        .arg(bounds)
        .arg(w)
        .arg(scale)
        .arg(zp)
        .arg(slot_map)
        .arg_i32(n as i32)
        .arg_i32(rows as i32)
        .arg_i32(cols as i32)
        .arg_i32(groups as i32)
        .arg_i32(slots as i32)
        .arg(row_map)
        .arg(src_row)
        .arg_i32(i32::from(scatter))
        .arg_i32(i32::from(gsrc))
        .aux(&[slots, rows])
        .with_shape(Dtype::F16, vec![n, rows])
}

/// **Paged 波划分**（刀 B）：`plan`（miss 的 (expert, slot) 对）+ `off[K+1]`
/// （dispatch 序前缀和）→ 互不相交的命中/缺失两波：`slots[n]` + `bounds[2n]`。
///
/// `dst` 约定 = `hit_slots`（登记表里**第一个** `t_out` 走 `SlotSrc::Out`，
/// 其余张量槽按声明序当父依赖传 —— 与 `owl_moe_paged_plan_f32` 同律）。
/// 尾部（`n..K`）由核内清零 ⇒ map GEMM 的固定 grid 会早退。
#[allow(clippy::too_many_arguments)]
pub fn moe_wave_split(
    plan: &TensorOps,
    plan_count: &TensorOps,
    off: &TensorOps,
    hit_slots: &TensorOps,
    hit_bounds: &TensorOps,
    n_hit: &TensorOps,
    miss_slots: &TensorOps,
    miss_bounds: &TensorOps,
    n_miss: &TensorOps,
    slots: usize,
) -> TensorOps {
    let bad = |detail: String| TensorOps::poisoned(Dtype::U32, vec![slots], detail);
    if plan.dtype != Dtype::U32 || plan.shape() != [2 * slots] {
        return bad(format!(
            "moe_wave_split: plan 必须是 U32 [{}]，得到 {:?} {:?}",
            2 * slots,
            plan.dtype,
            plan.shape()
        ));
    }
    if plan_count.dtype != Dtype::U32 || plan_count.shape() != [1] {
        return bad("moe_wave_split: plan_count 必须是 U32 [1]".into());
    }
    if off.dtype != Dtype::F32 || off.shape() != [slots + 1] {
        return bad(format!(
            "moe_wave_split: off 必须是 F32 [{}]，得到 {:?} {:?}",
            slots + 1,
            off.dtype,
            off.shape()
        ));
    }
    for (name, t, want) in [
        ("hit_slots", hit_slots, Dtype::U32),
        ("miss_slots", miss_slots, Dtype::U32),
        ("n_hit", n_hit, Dtype::U32),
        ("n_miss", n_miss, Dtype::U32),
        ("hit_bounds", hit_bounds, Dtype::F32),
        ("miss_bounds", miss_bounds, Dtype::F32),
    ] {
        if t.dtype != want {
            return bad(format!(
                "moe_wave_split: {name} 必须是 {want:?}，得到 {:?}",
                t.dtype
            ));
        }
    }
    if hit_bounds.shape() != [2 * slots] || miss_bounds.shape() != [2 * slots] {
        return bad("moe_wave_split: bounds 必须是 [2K]".into());
    }
    TensorOps::call_dst(hit_slots, SemanticKernel::MoeWaveSplit)
        .arg(plan)
        .arg(plan_count)
        .arg(off)
        .arg(hit_bounds)
        .arg(n_hit)
        .arg(miss_slots)
        .arg(miss_bounds)
        .arg(n_miss)
        .arg_i32(slots as i32)
        .aux(&[slots])
        .with_shape(Dtype::U32, vec![slots])
}

/// **MoE gate+up+SiLU 单核融合**（verify T=2..16）。
///
/// 两个 W4A16 矩阵在同一个 K 循环里解码，A 只搬一次；输出直接是
/// `silu(gate) ⊙ up`，不再落 gate/up 两份全局中间。形状/布局与
/// [`moe_expert_gemm_w4a16`] 完全同源。
#[allow(clippy::too_many_arguments)]
pub fn moe_expert_gate_up_silu_w4a16(
    xe: &TensorOps,
    off: &TensorOps,
    wg: &TensorOps,
    sg: &TensorOps,
    zg: &TensorOps,
    wu: &TensorOps,
    su: &TensorOps,
    zu: &TensorOps,
    n: usize,
    rows: usize,
    cols: usize,
    experts: usize,
    src_row: Option<&TensorOps>,
) -> TensorOps {
    let bad = |detail: String| TensorOps::poisoned(Dtype::F16, vec![n, rows], detail);
    for (name, w, s, z) in [("gate", wg, sg, zg), ("up", wu, su, zu)] {
        if w.dtype != Dtype::U8 || s.dtype != Dtype::BF16 || z.dtype != Dtype::U32 {
            return bad(format!(
                "moe_expert_gate_up_silu_w4a16: {name} dtype 必须是 U8/BF16/U32，得到 {:?}/{:?}/{:?}",
                w.dtype, s.dtype, z.dtype
            ));
        }
        if !cols.is_multiple_of(32) || !rows.is_multiple_of(8) {
            return bad(format!(
                "moe_expert_gate_up_silu_w4a16: cols % 32 与 rows % 8 必须为 0，得 {cols}/{rows}"
            ));
        }
        let groups = cols / 32;
        let want_w = [experts * rows, cols / 2];
        let want_s = [experts * rows, groups];
        let want_z = [experts * rows.div_ceil(8), groups];
        if w.shape() != want_w {
            return bad(format!(
                "moe_expert_gate_up_silu_w4a16: {name}.w {:?} ≠ {want_w:?}",
                w.shape()
            ));
        }
        if s.shape() != want_s {
            return bad(format!(
                "moe_expert_gate_up_silu_w4a16: {name}.scale {:?} ≠ {want_s:?}",
                s.shape()
            ));
        }
        if z.shape() != want_z {
            return bad(format!(
                "moe_expert_gate_up_silu_w4a16: {name}.zp {:?} ≠ {want_z:?}",
                z.shape()
            ));
        }
    }
    if let Some(sr) = src_row {
        if xe.shape().len() != 2 || xe.shape()[1] != cols {
            return bad(format!(
                "moe_expert_gate_up_silu_w4a16(gsrc): xe {:?} 末维必须是 cols={cols}",
                xe.shape()
            ));
        }
        if sr.shape() != [n] {
            return bad(format!(
                "moe_expert_gate_up_silu_w4a16(gsrc): src_row {:?} ≠ [{n}]",
                sr.shape()
            ));
        }
    } else if xe.shape() != [n, cols] {
        return bad(format!(
            "moe_expert_gate_up_silu_w4a16: xe {:?} ≠ [{n}, {cols}]",
            xe.shape()
        ));
    }
    let groups = cols / 32;
    // v2（2026-12-08）：单级 smem + 寄存器预取 + BK=256 整 cache line 行；
    // 单元基准 90.7 → 56.7 µs/发（T=5、D=34），逐位同 v1。形状不合就走 v1。
    let v2 = cols.is_multiple_of(256) && groups.is_multiple_of(8) && rows.is_multiple_of(32);
    if src_row.is_some() && !v2 {
        return bad("moe_expert_gate_up_silu_w4a16: src_row 只接 v2 几何（cols%256 / groups%8 / rows%32）".to_string());
    }
    // **gsrc 档**（B 卷的分派表会走这里）：本卷的 gsrc 是**独立入口**
    // `..._v2_gsrc_f16`（同一份 `gu2_body<1>` 模板，编译期内联），不是给
    // v2 入口加运行期 flag —— 参数表不同，混用会静默错位。
    if let Some(src) = src_row {
        return moe_expert_gate_up_silu_w4a16_gsrc(
            xe, off, src, wg, sg, zg, wu, su, zu, n, rows, cols, experts,
        );
    }
    let k = if v2 {
        SemanticKernel::MoeExpertGateUpSiluW4a16V2F16
    } else {
        SemanticKernel::MoeExpertGateUpSiluW4a16F16
    };
    // ⚠️ **到这里的 `src_row` 恒为 None**（gsrc 档在上面的早退里走独立入口
    // `..._v2_gsrc_f16`）⇒ v1/v2 两个非 gsrc 入口都只有 **8 个父张量**
    // （xe/off/wg/sg/zg/wu/su/zu），没有 src_row 也没有 gsrc 标量。
    // 2026-12-17 复核：旧代码在 v2 档仍追加了占位 `src_row` + `gsrc` 标量
    // （照抄 gsrc 的参数表），与 V2F16 的 KernelSpec 对不上 ⇒ assembly 期
    // panic（`签名 T 槽 8 != 父依赖 9`，`awq_kernel_matches_cpu_reference` /
    // `awq_gu_fused_matches_separate_large` 两条门就是被它顶红的）。
    let call = TensorOps::call(k)
        .arg(xe)
        .arg(off)
        .arg(wg)
        .arg(sg)
        .arg(zg)
        .arg(wu)
        .arg(su)
        .arg(zu)
        .arg_i32(n as i32)
        .arg_i32(rows as i32)
        .arg_i32(cols as i32)
        .arg_i32(groups as i32)
        .arg_i32(experts as i32);
    call.aux(&[n, rows, cols, groups, experts])
        .with_shape(Dtype::F16, vec![n, rows])
}

/// **gate|up|SiLU 单核 + A 行 gather**（F6，2026-12-10）：与
/// [`moe_expert_gate_up_silu_w4a16`] 同算术同几何，只是 A 行由 `src_row` 取
/// （刀 A 的「gather 折进 GEMM」档）⇒ Qwen4 decode/verify 从
/// `gsrc×2 + silu_mul`（3 发）降到 **1 发**，且 x 行只 stage 一次。
#[allow(clippy::too_many_arguments)]
pub fn moe_expert_gate_up_silu_w4a16_gsrc(
    xe: &TensorOps,
    off: &TensorOps,
    src_row: &TensorOps,
    wg: &TensorOps,
    sg: &TensorOps,
    zg: &TensorOps,
    wu: &TensorOps,
    su: &TensorOps,
    zu: &TensorOps,
    n: usize,
    rows: usize,
    cols: usize,
    experts: usize,
) -> TensorOps {
    let bad = |detail: String| TensorOps::poisoned(Dtype::F16, vec![n, rows], detail);
    if src_row.dtype != Dtype::F32 || src_row.shape() != [n] {
        return bad(format!(
            "moe_expert_gate_up_silu_w4a16_gsrc: src_row 需 F32 [{n}]，得到 {:?} {:?}",
            src_row.dtype,
            src_row.shape()
        ));
    }
    if !cols.is_multiple_of(256) || !(cols / 32).is_multiple_of(8) || !rows.is_multiple_of(32) {
        return bad(format!(
            "moe_expert_gate_up_silu_w4a16_gsrc: 形状前提不成立（cols={cols} rows={rows}）"
        ));
    }
    let groups = cols / 32;
    TensorOps::call(SemanticKernel::MoeExpertGateUpSiluW4a16V2GsrcF16)
        .arg(xe)
        .arg(off)
        .arg(src_row)
        .arg(wg)
        .arg(sg)
        .arg(zg)
        .arg(wu)
        .arg(su)
        .arg(zu)
        .arg_i32(n as i32)
        .arg_i32(rows as i32)
        .arg_i32(cols as i32)
        .arg_i32(groups as i32)
        .arg_i32(experts as i32)
        .aux(&[n, rows, cols, groups, experts])
        .with_shape(Dtype::F16, vec![n, rows])
}

/// **MoE expert W4A16 GEMV**（decode；与 grouped GEMM 同语义同 bank 布局）。
///
/// 一 warp 一行、16 B/lane（32 nibble）；`grid = (ceil(rows/(4/qsplit)), n)`，
/// `block.y` = dispatch 行，expert 由 `off[E+1]` 二分。
#[allow(clippy::too_many_arguments)]
pub fn moe_expert_gemv_w4a16(
    xe: &TensorOps,
    off: &TensorOps,
    w: &TensorOps,
    scale: &TensorOps,
    zp: &TensorOps,
    n: usize,
    rows: usize,
    cols: usize,
    experts: usize,
) -> TensorOps {
    let bad = |detail: String| TensorOps::poisoned(Dtype::F16, vec![n, rows], detail);
    if !cols.is_multiple_of(32) || !rows.is_multiple_of(8) {
        return bad(format!(
            "moe_expert_gemv_w4a16: cols % 32 与 rows % 8 必须为 0，得 {cols}/{rows}"
        ));
    }
    let groups = cols / 32;
    let want_w = [experts * rows, cols / 2];
    let want_s = [experts * rows, groups];
    let want_z = [experts * rows.div_ceil(8), groups];
    if w.shape() != want_w || scale.shape() != want_s || zp.shape() != want_z {
        return bad(format!(
            "moe_expert_gemv_w4a16: bank 形状不符（w {:?}/{want_w:?}, s {:?}/{want_s:?}, zp {:?}/{want_z:?}）",
            w.shape(), scale.shape(), zp.shape()
        ));
    }
    if xe.shape() != [n, cols] {
        return bad(format!(
            "moe_expert_gemv_w4a16: xe {:?} ≠ [{n}, {cols}]",
            xe.shape()
        ));
    }
    let qsplit = owl_kernels::driver::elems::gemv_w4a16_qsplit(cols);
    let rpw = owl_kernels::driver::elems::gemv_w4a16_rpw(cols, n, rows);
    TensorOps::call(SemanticKernel::MoeExpertGemvW4a16F16)
        .arg(xe)
        .arg(off)
        .arg(w)
        .arg(scale)
        .arg(zp)
        .arg_i32(n as i32)
        .arg_i32(rows as i32)
        .arg_i32(cols as i32)
        .arg_i32(groups as i32)
        .arg_i32(experts as i32)
        .arg_i32(qsplit as i32)
        .arg_i32(rpw as i32)
        .aux(&[n, rows, cols, groups, experts])
        .with_shape(Dtype::F16, vec![n, rows])
}

/// **HC down 专用 f16-scale g32 GEMV**（无 off、单 expert）：
/// `xe [n, cols] F16`、`w [rows, cols/8] U32`、`s [rows, groups] F16`、
/// `zp [rows/8, groups] U32`；qsplit 固定 4。
#[allow(clippy::too_many_arguments)]
pub fn hc_down_gemv_w4a16_f16scale(
    xe: &TensorOps,
    w: &TensorOps,
    scale: &TensorOps,
    zp: &TensorOps,
    n: usize,
    rows: usize,
    cols: usize,
    groups: usize,
) -> TensorOps {
    let bad = |detail: String| TensorOps::poisoned(Dtype::F16, vec![n, rows], detail);
    if w.dtype != Dtype::U32 || scale.dtype != Dtype::F16 || zp.dtype != Dtype::U32 {
        return bad(format!(
            "hc_down_gemv_w4a16_f16scale: dtype 必须是 U32/F16/U32，得到 {:?}/{:?}/{:?}",
            w.dtype, scale.dtype, zp.dtype
        ));
    }
    if w.shape() != [rows, cols / 8]
        || scale.shape() != [rows, groups]
        || zp.shape() != [rows.div_ceil(8), groups]
    {
        return bad(format!(
            "hc_down_gemv_w4a16_f16scale: bank 形状不符（w {:?}, s {:?}, zp {:?}）",
            w.shape(),
            scale.shape(),
            zp.shape()
        ));
    }
    if xe.shape() != [n, cols] {
        return bad(format!(
            "hc_down_gemv_w4a16_f16scale: xe {:?} ≠ [{n}, {cols}]",
            xe.shape()
        ));
    }
    // qsplit=4 时每个 row 组只算 1 行：核内 reduce 的 `tid < rows_per_cta`
    // 才与 row 一一对应（rpw>1 会读未初始化的 red 槽）。
    let rpw = 1usize;
    TensorOps::call(SemanticKernel::HcDownGemvW4a16F16Scale)
        .arg(xe)
        .arg(w)
        .arg(scale)
        .arg(zp)
        .arg_i32(n as i32)
        .arg_i32(rows as i32)
        .arg_i32(cols as i32)
        .arg_i32(groups as i32)
        .arg_i32(4)
        .arg_i32(rpw as i32)
        .aux(&[n, rows, cols, groups])
        .with_shape(Dtype::F16, vec![n, rows])
}

/// **f16-scale g32 GEMV**（2026-12-10；HC down 小矩阵）：
/// dense g32 bank 的 `q/sc/zp`，scale 是 **F16**（不是 expert bank 的 BF16）。
/// 形状 `w [E*rows, cols/8] U32`、`s [E*rows, groups] F16`、`zp [E*rows/8, groups] U32`。
#[allow(clippy::too_many_arguments)]
pub fn moe_expert_gemv_w4a16_f16scale(
    xe: &TensorOps,
    off: &TensorOps,
    w: &TensorOps,
    scale: &TensorOps,
    zp: &TensorOps,
    n: usize,
    rows: usize,
    cols: usize,
    groups: usize,
    experts: usize,
    qsplit: usize,
) -> TensorOps {
    let bad = |detail: String| TensorOps::poisoned(Dtype::F16, vec![n, rows], detail);
    if w.dtype != Dtype::U32 || scale.dtype != Dtype::F16 || zp.dtype != Dtype::U32 {
        return bad(format!(
            "moe_expert_gemv_w4a16_f16scale: dtype 必须是 U32/F16/U32，得到 {:?}/{:?}/{:?}",
            w.dtype, scale.dtype, zp.dtype
        ));
    }
    let want_w = [experts * rows, cols / 8];
    let want_s = [experts * rows, groups];
    let want_z = [experts * rows.div_ceil(8), groups];
    if w.shape() != want_w || scale.shape() != want_s || zp.shape() != want_z {
        return bad(format!(
            "moe_expert_gemv_w4a16_f16scale: bank 形状不符（w {:?}/{want_w:?}, s {:?}/{want_s:?}, zp {:?}/{want_z:?}）",
            w.shape(),
            scale.shape(),
            zp.shape()
        ));
    }
    if xe.shape() != [n, cols] {
        return bad(format!(
            "moe_expert_gemv_w4a16_f16scale: xe {:?} ≠ [{n}, {cols}]",
            xe.shape()
        ));
    }
    // qsplit=4 档：rpw 必须与 driver pick 同一常量（red[32] 容量约束）
    let rpw = owl_kernels::driver::elems::GEMV_W4A16_RPW_QSPLIT4;
    TensorOps::call(SemanticKernel::MoeExpertGemvW4a16F16Scale)
        .arg(xe)
        .arg(off)
        .arg(w)
        .arg(scale)
        .arg(zp)
        .arg_i32(n as i32)
        .arg_i32(rows as i32)
        .arg_i32(cols as i32)
        .arg_i32(groups as i32)
        .arg_i32(experts as i32)
        .arg_i32(qsplit as i32)
        .arg_i32(rpw as i32)
        .aux(&[n, rows, cols, groups, experts])
        .with_shape(Dtype::F16, vec![n, rows])
}

/// **GEMV 的 A 行映射版**（gather 折进 decode）：A 行 r 读 `xe[src_row[r]]`。
/// 与 `moe_expert_gemv_w4a16` 比，只多了 `src_row`（F32 行号）一个槽；
/// 几何/算术完全同源 ⇒ 与「gather + GEMV」逐位一致（门见
/// `awq_gemv_gsrc_matches_gather`）。
#[allow(clippy::too_many_arguments)]
pub fn moe_expert_gemv_w4a16_gsrc(
    xe: &TensorOps,
    off: &TensorOps,
    src_row: &TensorOps,
    w: &TensorOps,
    scale: &TensorOps,
    zp: &TensorOps,
    n: usize,
    rows: usize,
    cols: usize,
    experts: usize,
) -> TensorOps {
    let bad = |detail: String| TensorOps::poisoned(Dtype::F16, vec![n, rows], detail);
    if !cols.is_multiple_of(32) || !rows.is_multiple_of(8) {
        return bad(format!(
            "moe_expert_gemv_w4a16_gsrc: cols % 32 与 rows % 8 必须为 0，得 {cols}/{rows}"
        ));
    }
    let groups = cols / 32;
    let want_w = [experts * rows, cols / 2];
    let want_s = [experts * rows, groups];
    let want_z = [experts * rows.div_ceil(8), groups];
    if w.shape() != want_w || scale.shape() != want_s || zp.shape() != want_z {
        return bad(format!(
            "moe_expert_gemv_w4a16_gsrc: bank 形状不符（w {:?}/{want_w:?}, s {:?}/{want_s:?}, zp {:?}/{want_z:?}）",
            w.shape(), scale.shape(), zp.shape()
        ));
    }
    if xe.shape().len() != 2 || xe.shape()[1] != cols {
        return bad(format!(
            "moe_expert_gemv_w4a16_gsrc: xe {:?} 末维必须是 cols={cols}",
            xe.shape()
        ));
    }
    if src_row.shape() != [n] || src_row.dtype() != Dtype::F32 {
        return bad(format!(
            "moe_expert_gemv_w4a16_gsrc: src_row {:?}/{:?} 必须是 [n] F32",
            src_row.shape(),
            src_row.dtype()
        ));
    }
    let qsplit = owl_kernels::driver::elems::gemv_w4a16_qsplit(cols);
    let rpw = owl_kernels::driver::elems::gemv_w4a16_rpw(cols, n, rows);
    TensorOps::call(SemanticKernel::MoeExpertGemvW4a16GsrcF16)
        .arg(xe)
        .arg(off)
        .arg(src_row)
        .arg(w)
        .arg(scale)
        .arg(zp)
        .arg_i32(n as i32)
        .arg_i32(rows as i32)
        .arg_i32(cols as i32)
        .arg_i32(groups as i32)
        .arg_i32(experts as i32)
        .arg_i32(qsplit as i32)
        .arg_i32(rpw as i32)
        .aux(&[n, rows, cols, groups, experts])
        .with_shape(Dtype::F16, vec![n, rows])
}

/// **decode T=1 的 gate|up|SiLU 单发 gsrc GEMV**：与
/// `gate gsrc + up gsrc + silu_mul` **逐位相同**（同一累加/归约序 + 同 f16 舍入）。
#[allow(clippy::too_many_arguments)]
pub fn moe_expert_gemv_w4a16_gsrc_gu_silu(
    xe: &TensorOps,
    off: &TensorOps,
    src_row: &TensorOps,
    wg: &TensorOps,
    sg: &TensorOps,
    zg: &TensorOps,
    wu: &TensorOps,
    su: &TensorOps,
    zu: &TensorOps,
    n: usize,
    rows: usize,
    cols: usize,
    experts: usize,
) -> TensorOps {
    let bad = |detail: String| TensorOps::poisoned(Dtype::F16, vec![n, rows], detail);
    if !cols.is_multiple_of(32) || !rows.is_multiple_of(8) {
        return bad(format!(
            "moe_expert_gemv_w4a16_gsrc_gu_silu: cols % 32 与 rows % 8 必须为 0，得 {cols}/{rows}"
        ));
    }
    let groups = cols / 32;
    let want_w = [experts * rows, cols / 2];
    let want_s = [experts * rows, groups];
    let want_z = [experts * rows.div_ceil(8), groups];
    for (name, w, s, z) in [("gate", wg, sg, zg), ("up", wu, su, zu)] {
        if w.dtype != Dtype::U8 || s.dtype != Dtype::BF16 || z.dtype != Dtype::U32 {
            return bad(format!(
                "moe_expert_gemv_w4a16_gsrc_gu_silu: {name} dtype 必须是 U8/BF16/U32，得到 {:?}/{:?}/{:?}",
                w.dtype, s.dtype, z.dtype
            ));
        }
        if w.shape() != want_w || s.shape() != want_s || z.shape() != want_z {
            return bad(format!(
                "moe_expert_gemv_w4a16_gsrc_gu_silu: {name} bank 形状不符（w {:?}/{:?}, s {:?}/{:?}, zp {:?}/{:?}）",
                w.shape(), want_w, s.shape(), want_s, z.shape(), want_z
            ));
        }
    }
    if xe.shape().len() != 2 || xe.shape()[1] != cols {
        return bad(format!(
            "moe_expert_gemv_w4a16_gsrc_gu_silu: xe {:?} 末维必须是 cols={cols}",
            xe.shape()
        ));
    }
    if src_row.shape() != [n] || src_row.dtype() != Dtype::F32 {
        return bad(format!(
            "moe_expert_gemv_w4a16_gsrc_gu_silu: src_row {:?}/{:?} 必须是 [n] F32",
            src_row.shape(),
            src_row.dtype()
        ));
    }
    let rpw = owl_kernels::driver::elems::gemv_w4a16_rpw(cols, n, rows);
    TensorOps::call(SemanticKernel::MoeExpertGemvW4a16GsrcGuSiluF16)
        .arg(xe)
        .arg(off)
        .arg(src_row)
        .arg(wg)
        .arg(sg)
        .arg(zg)
        .arg(wu)
        .arg(su)
        .arg(zu)
        .arg_i32(n as i32)
        .arg_i32(rows as i32)
        .arg_i32(cols as i32)
        .arg_i32(groups as i32)
        .arg_i32(experts as i32)
        .arg_i32(rpw as i32)
        .aux(&[n, rows, cols, groups, experts])
        .with_shape(Dtype::F16, vec![n, rows])
}

/// **MoE expert GEMV**（decode 形态；与 grouped GEMM 同语义同 bank 布局）。
///
/// 每个 dispatch 行做一次单 token GEMV —— decode 时每个 expert 通常只有
/// 1~2 个 token，BM=64 的 grouped GEMM 会补零浪费 30~60×。
#[allow(clippy::too_many_arguments)] // 显式参数按契约展开
pub fn moe_expert_gemv(
    xe: &TensorOps,
    off: &TensorOps,
    w: &TensorOps,
    scale: &TensorOps,
    n: usize,
    rows: usize,
    cols: usize,
    experts: usize,
) -> TensorOps {
    let bad = |detail: String| TensorOps::poisoned(Dtype::F16, vec![n, rows], detail);
    if let Some(e) = bank_check(xe, off, w, scale, n, rows, cols, experts, "moe_expert_gemv") {
        return bad(e);
    }
    let qsplit = owl_kernels::driver::elems::gemv_f8w_qsplit(cols);
    TensorOps::call(SemanticKernel::MoeExpertGemvF8wF16)
        .arg(xe)
        .arg(off)
        .arg(w)
        .arg(scale)
        .arg_i32(n as i32)
        .arg_i32(rows as i32)
        .arg_i32(cols as i32)
        .arg_i32((cols / F8_SCALE_BLOCK) as i32)
        .arg_i32(experts as i32)
        .arg_i32(qsplit as i32)
        .aux(&[n, rows, cols])
        .with_shape(Dtype::F16, vec![n, rows])
}

// ============================================================================
// **W4A8 档**（2026-12-06；AWQ-INT4 × per-token int8 激活）
//
// 与 W4A16 **同一 bank 布局**（`w` nibble / `s` bf16 / `zp` int4-packed 全部不动）
// ⇒ 装载面零改动；差别只有两件：
//   ① 激活先过 `moe_quant_i8_row`（per-token absmax/127，无全局因子）；
//   ② GEMM 走 int8 张量核，**每个 k32 组**做一次 `f32 += s[n,g]·Σ(q-zp)a`
//      （组缩放沿 k 变化，不能像 W8A8 那样收尾一次乘）。
//
// 为什么只在 prefill 选它：decode 的 M=1 是**权重带宽**形态（4bit 已经最小），
// int8 激活不省流量，反而多一发量化核 ⇒ 收益为负。
// ============================================================================

/// MoE 激活 per-token int8 量化：`q[t,k]` + `scales[t]`。
///
/// 语义与 dense W4A8 的 `quant_int8_row` 逐点一致（absmax/127、RNE + 饱和），
/// 只是没有 `mul` 全局因子（专家侧无 marlin 归一分母）。
pub fn moe_quant_i8_row(x: &TensorOps, n: usize, cols: usize) -> (TensorOps, TensorOps) {
    let bad = |detail: String| {
        (
            TensorOps::poisoned(Dtype::I8, vec![n, cols], detail.clone()),
            TensorOps::poisoned(Dtype::F32, vec![n], detail),
        )
    };
    if x.dtype != Dtype::F16 || x.shape() != [n, cols] {
        return bad(format!(
            "moe_quant_i8_row: x 必须是 F16 [{n}, {cols}]，得到 {:?} {:?}",
            x.dtype,
            x.shape()
        ));
    }
    if !cols.is_multiple_of(32) || n == 0 {
        return bad(format!(
            "moe_quant_i8_row: cols%32 / n>0 必须成立（{cols}/{n}）"
        ));
    }
    let scales = TensorOps::uninit(Dtype::F32, vec![n]);
    let q = TensorOps::call(SemanticKernel::MoeQuantI8RowF16)
        .arg(x)
        .arg_i32(n as i32)
        .arg_i32(cols as i32)
        .arg(&scales)
        .aux(&[n])
        .with_shape(Dtype::I8, vec![n, cols]);
    (q, scales)
}

/// **map 版激活量化**（2026-12-20）：只量化 `bounds[2·slots]` 覆盖的行。
///
/// 旧形 `moe_quant_i8_row` 在每个 ring/wave 批里都量化整张 `[n, cols]`
/// （8192×512 × 3 波/层），nsys 实测占 compute 流 ~1.4ms/层。本版先一发
/// 单 CTA 把 bounds 写成 U8 mask，再按 mask 早退；**有效行的算式与旧核逐位
/// 相同**（同一个 per-row absmax/127 归约），下游 map GEMM 只读 bounds 行。
#[allow(clippy::too_many_arguments)]
pub fn moe_quant_i8_row_map(
    x: &TensorOps,
    bounds: &TensorOps,
    slot_map: &TensorOps,
    n: usize,
    cols: usize,
    slots: usize,
) -> (TensorOps, TensorOps) {
    let bad = |detail: String| {
        (
            TensorOps::poisoned(Dtype::I8, vec![n, cols], detail.clone()),
            TensorOps::poisoned(Dtype::F32, vec![n], detail),
        )
    };
    if x.dtype != Dtype::F16 || x.shape() != [n, cols] {
        return bad(format!(
            "moe_quant_i8_row_map: x 必须是 F16 [{n}, {cols}]，得到 {:?} {:?}",
            x.dtype,
            x.shape()
        ));
    }
    if !cols.is_multiple_of(32) || n == 0 || slots == 0 {
        return bad(format!(
            "moe_quant_i8_row_map: cols%32 / n>0 / slots>0 必须成立（{cols}/{n}/{slots}）"
        ));
    }
    if bounds.dtype != Dtype::F32 || bounds.shape() != [2 * slots] {
        return bad(format!(
            "moe_quant_i8_row_map: bounds {:?}/{:?} 必须是 [{},] F32",
            bounds.dtype,
            bounds.shape(),
            2 * slots
        ));
    }
    if slot_map.dtype != Dtype::U32 || slot_map.shape() != [slots] {
        return bad(format!(
            "moe_quant_i8_row_map: slot_map {:?}/{:?} 必须是 [{slots}] U32",
            slot_map.dtype,
            slot_map.shape()
        ));
    }
    let mask_u = TensorOps::uninit(Dtype::U8, vec![n]);
    let mask = TensorOps::call_dst(&mask_u, SemanticKernel::MoeQuantRowMaskU8)
        .arg(bounds)
        .arg(slot_map)
        .arg_i32(n as i32)
        .arg_i32(slots as i32)
        .aux(&[n, slots])
        .with_shape(Dtype::U8, vec![n]);
    let scales = TensorOps::uninit(Dtype::F32, vec![n]);
    let q = TensorOps::call(SemanticKernel::MoeQuantI8RowMapF16)
        .arg(x)
        .arg(&mask)
        .arg(&scales)
        .arg_i32(n as i32)
        .arg_i32(cols as i32)
        .aux(&[n, cols])
        .with_shape(Dtype::I8, vec![n, cols]);
    (q, scales)
}

/// **MoE grouped expert W4A8 GEMM**（`off` 前缀和分组；plain 档）。
#[allow(clippy::too_many_arguments)]
pub fn moe_expert_gemm_w4a8(
    a: &TensorOps,
    a_s: &TensorOps,
    off: &TensorOps,
    w: &TensorOps,
    scale: &TensorOps,
    zp: &TensorOps,
    src_row: &TensorOps, // gsrc 档：A 行来源（否则忽略）
    gsrc: bool,
    n: usize,
    rows: usize,
    cols: usize,
    experts: usize,
) -> TensorOps {
    gemm_w4a8_impl(
        None,
        false,
        a,
        a_s,
        off,
        w,
        scale,
        zp,
        &no_row_map(),
        src_row,
        gsrc,
        n,
        rows,
        cols,
        experts,
    )
}

/// **两波 W4A8 GEMM**（`bounds` + `slot_map`；可写入既有块 `dst`）。
#[allow(clippy::too_many_arguments)]
pub fn moe_expert_gemm_w4a8_map(
    dst: Option<&TensorOps>,
    a: &TensorOps,
    a_s: &TensorOps,
    bounds: &TensorOps,
    w: &TensorOps,
    scale: &TensorOps,
    zp: &TensorOps,
    slot_map: &TensorOps,
    row_map: &TensorOps,
    src_row: &TensorOps,
    scatter: bool,
    gsrc: bool,
    n: usize,
    rows: usize,
    cols: usize,
    slots: usize,
) -> TensorOps {
    gemm_w4a8_map_impl(
        dst, scatter, a, a_s, bounds, w, scale, zp, slot_map, row_map, src_row, gsrc, n, rows,
        cols, slots,
    )
}

#[allow(clippy::too_many_arguments)]
fn check_w4a8(
    a: &TensorOps,
    a_s: &TensorOps,
    w: &TensorOps,
    scale: &TensorOps,
    zp: &TensorOps,
    n: usize,
    rows: usize,
    cols: usize,
    gsrc: bool,
    tag: &str,
) -> Option<String> {
    // **gsrc 档**（A 行由 `src_row` 给出）：A 是**源形态**（如 [T, H]），
    // 行数可以 < n（= T·K），核按 `src_row[m]` 取行与缩放；非 gsrc 档
    // A 就是 dispatch 序的 [n, cols]。2026-12-07 单卡分页档实测触发。
    let a_rows = if gsrc {
        a.shape().first().copied().unwrap_or(0)
    } else {
        n
    };
    if a.dtype != Dtype::I8 || a.shape().last().copied() != Some(cols) || a.shape().len() != 2 {
        return Some(format!(
            "{tag}: 激活必须是 I8 [{{>0}}, {cols}]（gsrc={gsrc}，n={n}），得到 {:?} {:?}",
            a.dtype,
            a.shape()
        ));
    }
    if !gsrc && a.shape() != [n, cols] {
        return Some(format!(
            "{tag}: 非 gsrc 档激活必须是 I8 [{n}, {cols}]，得到 {:?} {:?}",
            a.dtype,
            a.shape()
        ));
    }
    if a_s.dtype != Dtype::F32 || a_s.shape().len() != 1 || a_s.shape()[0] < a_rows {
        return Some(format!(
            "{tag}: a_s 必须是 F32 [>= {n}]，得到 {:?} {:?}",
            a_s.dtype,
            a_s.shape()
        ));
    }
    if w.dtype != Dtype::U8 || scale.dtype != Dtype::BF16 || zp.dtype != Dtype::U32 {
        return Some(format!(
            "{tag}: bank 必须 U8/BF16/U32，得到 {:?}/{:?}/{:?}",
            w.dtype, scale.dtype, zp.dtype
        ));
    }
    if !cols.is_multiple_of(64) || !rows.is_multiple_of(8) {
        return Some(format!("{tag}: cols%64 / rows%8 必须成立（{cols}/{rows}）"));
    }
    let groups = cols / 32;
    let (want_s, want_z) = ([rows, groups], [rows.div_ceil(8), groups]);
    if scale.shape().last().copied() != Some(groups)
        || zp.shape().last().copied() != Some(groups)
        || scale.shape().len() != 2
        || zp.shape().len() != 2
    {
        return Some(format!(
            "{tag}: scale/zp 末维必须是 groups={groups}，得到 {:?} {:?}",
            scale.shape(),
            zp.shape()
        ));
    }
    let _ = (want_s, want_z);
    None
}

#[allow(clippy::too_many_arguments)]
fn gemm_w4a8_impl(
    dst: Option<&TensorOps>,
    scatter: bool,
    a: &TensorOps,
    a_s: &TensorOps,
    off: &TensorOps,
    w: &TensorOps,
    scale: &TensorOps,
    zp: &TensorOps,
    row_map: &TensorOps,
    src_row: &TensorOps,
    gsrc: bool,
    n: usize,
    rows: usize,
    cols: usize,
    experts: usize,
) -> TensorOps {
    let groups = cols / 32;
    if let Some(e) = check_w4a8(
        a,
        a_s,
        w,
        scale,
        zp,
        n,
        rows,
        cols,
        gsrc,
        "moe_expert_gemm_w4a8",
    ) {
        return TensorOps::poisoned(Dtype::F16, vec![n, rows], e);
    }
    if off.dtype != Dtype::F32 || off.shape().len() != 1 || off.shape()[0] < experts + 1 {
        return TensorOps::poisoned(
            Dtype::F16,
            vec![n, rows],
            format!(
                "moe_expert_gemm_w4a8: off 必须是 F32 [>= E+1]，得到 {:?} {:?}",
                off.dtype,
                off.shape()
            ),
        );
    }
    // v2 几何（2026-12-09）：BN=32/BK=256 ⇒ 权重每行 128 B 整 cache line +
    // 每读一遍覆盖 32 行。与 v1 **逐位同**（组内 int32 精确、组升序 f32 收尾）。
    // 形状门：cols % 256 == 0（k 无尾块）。
    let kern = if cols.is_multiple_of(256) && groups.is_multiple_of(8) {
        SemanticKernel::MoeExpertGemmW4A8V2F16
    } else {
        SemanticKernel::MoeExpertGemmW4A8F16
    };
    let node = match dst {
        Some(d) => TensorOps::call_dst(d, kern),
        None => TensorOps::call(kern),
    };
    node.arg(a)
        .arg(a_s)
        .arg(off)
        .arg(w)
        .arg(scale)
        .arg(zp)
        .arg_i32(n as i32)
        .arg_i32(rows as i32)
        .arg_i32(cols as i32)
        .arg_i32(groups as i32)
        .arg_i32(experts as i32)
        .arg(row_map)
        .arg(src_row)
        .arg_i32(i32::from(scatter))
        .arg_i32(i32::from(gsrc))
        .aux(&[n, rows, cols, groups, experts])
        .with_shape(Dtype::F16, vec![n, rows])
}

#[allow(clippy::too_many_arguments)]
fn gemm_w4a8_map_impl(
    dst: Option<&TensorOps>,
    scatter: bool,
    a: &TensorOps,
    a_s: &TensorOps,
    bounds: &TensorOps,
    w: &TensorOps,
    scale: &TensorOps,
    zp: &TensorOps,
    slot_map: &TensorOps,
    row_map: &TensorOps,
    src_row: &TensorOps,
    gsrc: bool,
    n: usize,
    rows: usize,
    cols: usize,
    slots: usize,
) -> TensorOps {
    let groups = cols / 32;
    if let Some(e) = check_w4a8(
        a,
        a_s,
        w,
        scale,
        zp,
        n,
        rows,
        cols,
        gsrc,
        "moe_expert_gemm_w4a8_map",
    ) {
        return TensorOps::poisoned(Dtype::F16, vec![n, rows], e);
    }
    if bounds.dtype != Dtype::F32 || slot_map.dtype != Dtype::U32 {
        return TensorOps::poisoned(
            Dtype::F16,
            vec![n, rows],
            "moe_expert_gemm_w4a8_map: bounds 必须 F32 / slot_map 必须 U32".to_string(),
        );
    }
    // 生产走 k-outer/m 复用版（2026-12-20，逐位同旧 map；nsys 账里
    // w4a8_map 是 compute 流最大可削项，台子 p50 −23% gate/up / −14% down）。
    let node = match dst {
        Some(d) => TensorOps::call_dst(d, SemanticKernel::MoeExpertGemmW4A8MapKoutF16),
        None => TensorOps::call(SemanticKernel::MoeExpertGemmW4A8MapKoutF16),
    };
    node.arg(a)
        .arg(a_s)
        .arg(bounds)
        .arg(w)
        .arg(scale)
        .arg(zp)
        .arg(slot_map)
        .arg_i32(n as i32)
        .arg_i32(rows as i32)
        .arg_i32(cols as i32)
        .arg_i32(groups as i32)
        .arg_i32(slots as i32)
        .arg(row_map)
        .arg(src_row)
        .arg_i32(i32::from(scatter))
        .arg_i32(i32::from(gsrc))
        .aux(&[slots, rows])
        .with_shape(Dtype::F16, vec![n, rows])
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **专家核的声明面律**（不触设备）：槽 bank / slot 表 / xq 几何逐项校验。
    #[test]
    fn gguf_expert_gemm_declares_entry_rows_output() {
        use crate::formats::gguf::GgmlTy;
        let (entries, rows, k) = (4usize, 512usize, 2048usize);
        let (be, bb) = GgmlTy::Iq4Xs.block();
        let row_bytes = k / be * bb;
        let bank = TensorOps::zeros(Dtype::U8, vec![entries * rows, row_bytes]);
        let off = TensorOps::zeros(Dtype::F32, vec![entries + 1]);
        let xq = TensorOps::zeros(Dtype::U8, vec![entries, k / 32 * 36]);
        let y = expert_gguf_gemm(
            &bank,
            GgmlTy::Iq4Xs,
            &off,
            None,
            &xq,
            entries,
            rows,
            k,
            k,
            entries,
            0,
            rows,
        );
        assert_eq!(y.shape(), [entries, rows]);
        assert!(!y.is_poisoned(), "声明应合法: {:?}", y.err);

        // ↓ 各道响亮拒（错形状/错 dtype/越窗）
        assert!(
            expert_gguf_gemm(
                &bank,
                GgmlTy::Q4K,
                &off,
                None,
                &xq,
                entries,
                rows,
                k,
                k,
                entries,
                0,
                rows
            )
            .is_poisoned(),
            "型块宽不符必须拒"
        );
        assert!(
            expert_gguf_gemm(
                &bank,
                GgmlTy::Iq4Xs,
                &off,
                None,
                &xq,
                entries,
                rows,
                k,
                k,
                entries,
                1,
                rows
            )
            .is_poisoned(),
            "输出窗越界必须拒"
        );
        assert!(
            expert_gguf_gemm(
                &bank,
                GgmlTy::Iq4Xs,
                &off,
                None,
                &xq,
                entries,
                rows,
                1000,
                1000,
                entries,
                0,
                rows
            )
            .is_poisoned(),
            "k 非块宽整倍必须拒"
        );
        let bad_off = TensorOps::zeros(Dtype::F32, vec![entries]);
        assert!(
            expert_gguf_gemm(
                &bank,
                GgmlTy::Iq4Xs,
                &bad_off,
                None,
                &xq,
                entries,
                rows,
                k,
                k,
                entries,
                0,
                rows
            )
            .is_poisoned(),
            "off 表长度不符必须拒"
        );
    }

    /// **gate|up 一发的声明面律**（不触设备）：两个 bank 同几何 + rows 整块。
    #[test]
    fn gguf_expert_gu_disp_declares_q8_block_output() {
        use crate::formats::gguf::GgmlTy;
        let (entries, rows, k) = (4usize, 512usize, 2048usize);
        let (be, bb) = GgmlTy::Iq4Xs.block();
        let row_bytes = k / be * bb;
        let gate = TensorOps::zeros(Dtype::U8, vec![entries * rows, row_bytes]);
        let up = TensorOps::zeros(Dtype::U8, vec![entries * rows, row_bytes]);
        let off = TensorOps::zeros(Dtype::F32, vec![entries + 1]);
        let xq = TensorOps::zeros(Dtype::U8, vec![entries, k / 32 * 36]);
        let y = expert_gguf_gemm_gu_disp(
            &gate,
            &up,
            GgmlTy::Iq4Xs,
            &off,
            None,
            &xq,
            entries,
            entries,
            rows,
            k,
            k,
            entries,
        );
        assert_eq!(
            y.shape(),
            [entries, rows / 32 * 36],
            "输出 = act 的 q8_1 块"
        );
        assert_eq!(y.dtype, Dtype::U8);
        assert!(!y.is_poisoned(), "声明应合法: {:?}", y.err);

        // ↓ 响亮拒：rows 非 32 整块 / 两 bank 几何不同 / 型块宽不符 / xq 行数越界
        assert!(
            expert_gguf_gemm_gu_disp(
                &gate,
                &up,
                GgmlTy::Iq4Xs,
                &off,
                None,
                &xq,
                entries,
                entries,
                500,
                k,
                k,
                entries,
            )
            .is_poisoned(),
            "rows % 32 != 0 必须拒"
        );
        let up_bad = TensorOps::zeros(Dtype::U8, vec![entries * rows, row_bytes + 1]);
        assert!(
            expert_gguf_gemm_gu_disp(
                &gate,
                &up_bad,
                GgmlTy::Iq4Xs,
                &off,
                None,
                &xq,
                entries,
                entries,
                rows,
                k,
                k,
                entries,
            )
            .is_poisoned(),
            "两 bank 行宽不同必须拒"
        );
        assert!(
            expert_gguf_gemm_gu_disp(
                &gate,
                &up,
                GgmlTy::Q4K,
                &off,
                None,
                &xq,
                entries,
                entries,
                rows,
                k,
                k,
                entries,
            )
            .is_poisoned(),
            "型块宽不符必须拒"
        );
        assert!(
            expert_gguf_gemm_gu_disp(
                &gate,
                &up,
                GgmlTy::Iq4Xs,
                &off,
                None,
                &xq,
                entries,
                entries + 1,
                rows,
                k,
                k,
                entries,
            )
            .is_poisoned(),
            "xq_rows 越界必须拒"
        );
        // 支撑判据（单源）
        assert!(gu_disp_supported(GgmlTy::Iq4Xs, GgmlTy::Iq4Xs, 512));
        assert!(
            !gu_disp_supported(GgmlTy::Iq4Xs, GgmlTy::Q4K, 512),
            "型不同不可合发"
        );
        assert!(
            !gu_disp_supported(GgmlTy::Iq4Xs, GgmlTy::Iq4Xs, 500),
            "非 32 整块不可合发"
        );
    }

    fn f8(shape: Vec<usize>) -> TensorOps {
        TensorOps::zeros(Dtype::F8E4M3, shape)
    }

    #[test]
    fn declares_tokens_rows_output() {
        let (t, rows, cols) = (5usize, 512usize, 2048usize);
        let w = f8(vec![rows, cols]);
        let s = TensorOps::zeros(Dtype::F32, vec![rows / 128, cols / 128]);
        let x = TensorOps::zeros(Dtype::F16, vec![t, cols]);
        let y = expert_gemm(&w, &s, &x, t);
        assert_eq!(y.shape(), [t, rows]);
        assert_eq!(y.dtype, Dtype::F16);
        assert!(!y.is_poisoned());
    }

    #[test]
    fn bf16_activations_select_bf16_entry() {
        let w = f8(vec![256, 512]);
        let s = TensorOps::zeros(Dtype::F32, vec![2, 4]);
        let x = TensorOps::zeros(Dtype::BF16, vec![3, 512]);
        let y = expert_gemm(&w, &s, &x, 3);
        assert!(!y.is_poisoned());
        assert_eq!(y.dtype, Dtype::BF16);
    }

    #[test]
    fn scale_grid_and_cols_are_enforced() {
        let w = f8(vec![256, 500]); // 500 不是 128 的倍数
        let s = TensorOps::zeros(Dtype::F32, vec![2, 4]);
        let x = TensorOps::zeros(Dtype::F16, vec![1, 500]);
        let y = expert_gemm(&w, &s, &x, 1);
        assert!(y.is_poisoned(), "cols 非 128 整倍必须拒绝");

        let w = f8(vec![256, 512]);
        let s = TensorOps::zeros(Dtype::F32, vec![2, 8]); // 网格应为 [2,4]
        let x = TensorOps::zeros(Dtype::F16, vec![1, 512]);
        assert!(expert_gemm(&w, &s, &x, 1).is_poisoned());
    }

    #[test]
    fn non_fp8_weight_is_rejected() {
        let w = TensorOps::zeros(Dtype::I8, vec![256, 512]);
        let s = TensorOps::zeros(Dtype::F32, vec![2, 4]);
        let x = TensorOps::zeros(Dtype::F16, vec![1, 512]);
        let y = expert_gemm(&w, &s, &x, 1);
        assert!(y.is_poisoned(), "int8 权重不能走 block-FP8 核");
    }
}
