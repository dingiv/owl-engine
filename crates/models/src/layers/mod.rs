//! Qwen3.5 文本主干 layers(容器 + load 钩子 + forward 纯声明)。
//!
//! 生命周期三段(2026-09-25 用户裁决;与 TensorOps 完全对称):
//! - **`new` = 准备容器**(零数据、零副作用:登记槽位键名/形状/布局);
//! - **`load_ops(&self)` = 装载的纯描述**(返回 LoaderOps,零副作用;
//!   执行 = `interpreter::eval_load(ops, face, src)` → LoadedBlocks;
//!   毒值/缺键/长度违约在此收割);`mount(&mut self, blocks)` = 纯内存回填;
//! - **`forward` = 纯声明**(槽 decl():未装载 → 毒值声明,eval 边界收割
//!   —— 全程 total,零 panic 零 expect)。
//!
//! 复杂算子 = Kernel 节点(源经 `crate::kernels` 注册表按名取用,层内
//! 零源码);索引/位置量(ids/pos/slots)以 f32 数值形态过线
//! (<2^24 精度无损;S4 u32 索引律的 dtype 扩展留后)。
//!
//! 模块地图(试水批):
//! - [`linear`] / [`rmsnorm`] / [`mlp`]:纯语义算子层(双 face 可对拍)
//! - [`embedding`] / [`rope`]:Kernel 节点试水件
//! - [`attention`]:M-b 批(qk-norm 复用 rmsnorm w_off + gate 切分/naive attn kernel)
//! - [`gdn`]:M-c 批(GatedDeltaNet 18/24 层;批 1 gating 起逐核小步移植)
//! - [`decoder`]:M-d 批(DecoderLayer Full/Gdn 枚举 + 双残差)
//!
//! 主干(批 8)在 [`crate::model`](共有机制);Qwen3.5 预设在
//! [`crate::formats::qwen35`]。
//!
//! 未搬(试水通过后逐个立项,勿一把梭):
//! vision ViT(进行中:`feat/vision-tower`;已落 [`layernorm`] 第一件)、MTP、chunked prefill、量化。

// ── 布局律（2026-12-19 定稿）：**按模型族拥有，跨族靠继承** ──
//
// 1. **一族一个目录**：`qwen35/`、`qwen4/`、将来 `qwen5/`…… 该族**首创**的件住它自己目录
//    （mixer / 解码层 / 头 / 装载面），**不因为"现在只有两个模型在用"就往通用面搬**。
// 2. **继承**：后起的族直接 `use` 前族的件 —— Qwen4 的 GDN 就是
//    `crate::layers::qwen35::gdn::GatedDeltaNet`（"千问四继承千问三"写在 `use` 里，
//    一眼能看出来源与依赖方向）。
// 3. **通用面只放"与族无关的机制"**：任何 transformer 都用的 embedding / linear / mlp /
//    norm / 标准 full-attention / rope / mrope / vision / 草稿塔。它们没有族语义，
//    所以不进任何族目录。
// 4. 新族上线的动作 = 建目录 + 在自己的层里 `use` 现成件；**不改通用面的判据**。
pub mod qwen35;
pub mod qwen4;

pub mod attention;
pub mod dflash2;
pub mod draft_vocab;
pub mod embedding;
/// 前缀无感删除的 KV 基元(Δ 表 + 池内 K 原地重转)
pub mod layernorm;
pub mod linear;
pub mod mlp;
pub mod mrope;
pub mod rmsnorm;
pub mod rope;
pub mod vision;

// ============================================================================
// 层间共享 Kernel 帮手(声明构造;零状态)
// ============================================================================

use crate::TensorOps;

/// **逐元素乘常数**(f16/bf16;`2` 的幂 = 精确移位)。唯一消费者 =
/// GGUF 块型 GEMM 的**成对指数移位**(见 `Linear::forward` 的 out_dt 臂)。
/// `silu(x * s)` 融合（scale 按 f16 落盘一次，逐位等价 `scale16` 后接 `silu`）。
/// 只有 F16 臂；其它 dtype 由调用方回落逐项链。
pub(crate) fn scale_silu16(x: &TensorOps, s: f32) -> TensorOps {
    let shape = x.shape().to_vec();
    let n: usize = shape.iter().product();
    TensorOps::call(crate::ops::SemanticKernel::ScaleSilu)
        .arg(x)
        .arg_i32(n as i32)
        .arg_f32(s)
        .with_shape(x.dtype, shape)
}

pub(crate) fn scale16(x: &TensorOps, s: f32) -> TensorOps {
    let shape = x.shape().to_vec();
    let n: usize = shape.iter().product();
    TensorOps::call(crate::ops::SemanticKernel::Scale)
        .arg(x)
        .arg_i32(n as i32)
        .arg_f32(s)
        .with_shape(x.dtype, shape)
}

/// **f16 ↔ bf16 铸边界**(两向;同 dtype 直通,零节点)。
///
/// 唯一实现,两个消费者:
/// - 草稿路径(`dflash2::ensure_dt`,BF16 执行域的 cast 边界);
/// - `Linear` 的**输出 dtype 钉定**(GGUF 块型臂的 GEMM 核写 `half*` ⇒
///   BF16 草稿里必须铸回 BF16,否则下游按 BF16 读 F16 位型 = 静默错值)。
///
/// 其它 dtype 组合 = **调用方违约**(草稿执行域只有这两档),返回毒化节点
/// 而不是 panic(图内错误走毒化链)。
pub(crate) fn cast_16(x: &TensorOps, dt: crate::contract::Dtype) -> TensorOps {
    use crate::contract::Dtype;
    if x.dtype == dt {
        return x.clone();
    }
    let variant = match (x.dtype, dt) {
        (Dtype::F16, Dtype::BF16) => crate::ops::SemanticKernel::CastF16Bf16,
        (Dtype::BF16, Dtype::F16) => crate::ops::SemanticKernel::CastBf16F16,
        other => {
            return TensorOps::poisoned(
                dt,
                x.shape().to_vec(),
                format!("cast_16: 无 {other:?} 臂(草稿/GGUF 铸边界只接 f16↔bf16)"),
            )
        }
    };
    let shape = x.shape().to_vec();
    let n: usize = shape.iter().product();
    TensorOps::call(variant)
        .arg(x)
        .arg_i32(n as i32)
        .with_shape(dt, shape)
}

/// 非连续窄切物化(owl_narrow_strided_{f32,f16}):行展平
/// r ∈ [0, outer),dst[r·out_dim + d] = src[r·src_dim + start + d]。
/// attention q gate 切分 / GDN qkv 投影列切分与 conv 权重行切分共用。
/// dtype 跟随 src 声明(F5 整模切换;纯 gather 拷贝,f16 位型直搬)。
fn arena_offset_through_views(t: &TensorOps) -> Option<usize> {
    match &t.op {
        crate::ops::Op::Seg { .. } => Some(0),
        crate::ops::Op::Reshape => t
            .parents
            .first()
            .and_then(|p| arena_offset_through_views(p)),
        crate::ops::Op::SliceView { offset_elems } => t
            .parents
            .first()
            .and_then(|p| arena_offset_through_views(p))
            .map(|o| o + offset_elems),
        _ => None,
    }
}

pub(crate) fn narrow_strided(
    src: &TensorOps,
    outer: usize,
    src_dim: usize,
    start: usize,
    out_dim: usize,
    shape: crate::contract::Shape,
) -> TensorOps {
    // 刀1 快路:连续切片 → SliceView(零内核零节点派发)。平铺位置
    // r·src_dim + start + d 连续 ⟺ outer==1(单行)∨ src_dim==out_dim
    // (无跨行间隙)——两者平铺域同为 [start, start + outer·out_dim)。
    // decode T=1 的全部 narrow 命中此臂;非连续(prefill 批量)仍物化。
    //
    // **arena 段例外**（2026-12-16 协议约束）：`Arg::Segment` 只能指向
    // 段首，非零偏移的 SliceView 作为数据实参无法过线。段上取非零切片
    // ⇒ 退回 `Narrow` 物化核（源段仍以 offset 0 传入，核内按 start 读）。
    let arena_slices_nonzero = arena_offset_through_views(src)
        .map(|off| off + start != 0)
        .unwrap_or(false);
    if (outer == 1 || src_dim == out_dim) && !arena_slices_nonzero {
        return src.slice_view(start, shape);
    }
    let dt = src.dtype;
    if dt == crate::tensor::Dtype::F16 {
        return TensorOps::call(crate::ops::SemanticKernel::Narrow) // 哨兵:逐元素核,自动 1D ceil/256
            .arg(src)
            .arg_usize(outer)
            .arg_usize(src_dim)
            .arg_usize(start)
            .arg_usize(out_dim)
            .with_shape(dt, shape);
    }
    // f32 语义锚链同通道(名字 = driver 按 dt 单源)
    TensorOps::call(crate::ops::SemanticKernel::Narrow)
        .arg(src)
        .arg_usize(outer)
        .arg_usize(src_dim)
        .arg_usize(start)
        .arg_usize(out_dim)
        .with_shape(dt, shape)
}

/// 行栈 concat(PF1a;owl_concat_rows_f16,arity 16):n 份同形 [r, d]
/// → [n·r, d]。n ≤ 16(展开路径 = 测试锚封顶;生产 prefill 走 PF1b 批核
/// varlen 核,大 T 不经此核)。n < 16 多余指针位重复首块(核内防读)。
/// dtype 跟随首输入(f16)。
pub fn concat_rows(inputs: &[&TensorOps], r: usize, d: usize) -> TensorOps {
    let n = inputs.len();
    assert!(
        (1..=crate::kernel::CONCAT_ROWS_SLOTS).contains(&n),
        "concat_rows: arity 封顶 {},得 {n}",
        crate::kernel::CONCAT_ROWS_SLOTS
    );
    let dt = inputs[0].dtype;
    let mut k = if dt == crate::tensor::Dtype::F16 {
        TensorOps::call(crate::ops::SemanticKernel::Concat) // 哨兵:逐元素核,自动 1D ceil/256
    } else {
        // f32 语义锚链同通道
        TensorOps::call(crate::ops::SemanticKernel::Concat)
    };
    for i in 0..crate::kernel::CONCAT_ROWS_SLOTS {
        k = k.arg(inputs.get(i).copied().unwrap_or(inputs[0]));
    }
    k.arg_usize(n)
        .arg_usize(r)
        .arg_usize(d)
        .with_shape(dt, vec![n * r, d])
}

/// **列栈**：n 份同形 `[t, d]` → `[t, n·d]`（逐 token 拼列）。
///
/// 用途 = PLE 注入前的 4 条 HC 残差流拼接（`C = hc·H`）。行栈是
/// [`concat_rows`]；两者索引不同，别混。
pub fn concat_cols(inputs: &[&TensorOps], t: usize, d: usize) -> TensorOps {
    let n = inputs.len();
    assert!(
        (1..=crate::kernel::CONCAT_ROWS_SLOTS).contains(&n),
        "concat_cols: arity 封顶 {},得 {n}",
        crate::kernel::CONCAT_ROWS_SLOTS
    );
    let dt = inputs[0].dtype;
    if dt != crate::tensor::Dtype::F16 {
        // f32 语义锚链没有本核（生产 PLE 注入是 F16；CPU 参考走
        // `reference.rs` 的 op 级求值，不经模型注入面）—— 响亮拒绝，
        // 不静默返回错序数据。
        return TensorOps::poisoned(
            dt,
            vec![t, n * d],
            format!("concat_cols: 只接 F16（CPU 锚链请在 reference.rs 走 op 级求值），得到 {dt:?}"),
        );
    }
    let mut k = TensorOps::call(crate::ops::SemanticKernel::ConcatCols);
    for i in 0..crate::kernel::CONCAT_ROWS_SLOTS {
        k = k.arg(inputs.get(i).copied().unwrap_or(inputs[0]));
    }
    k.arg_usize(n)
        .arg_usize(t)
        .arg_usize(d)
        .with_shape(dt, vec![t, n * d])
}

/// 层级行栈(T > 8:组内 8 栈一层,组间再栈一层;T ≤ 64 = 单层嵌套,
/// 组均匀约束由调用方的块规则保证 —— 非末块对齐 8)。
pub(crate) fn concat_rows_hier(inputs: &[&TensorOps], d: usize) -> TensorOps {
    let n = inputs.len();
    assert!((1..=64).contains(&n), "concat_rows 层级栈封顶 64,得 {n}");
    if n <= 8 {
        return concat_rows(inputs, 1, d);
    }
    let groups: Vec<TensorOps> = inputs.chunks(8).map(|g| concat_rows(g, 1, d)).collect();
    let refs: Vec<&TensorOps> = groups.iter().collect();
    concat_rows(&refs, 8, d)
}
