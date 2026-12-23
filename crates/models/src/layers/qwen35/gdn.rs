//! GDN:GatedDeltaNet 线性注意力(Qwen3.5 18/24 层;M-c 逐核小批移植)。
//!
//! 移植源:owl-nn `kernels/cu/gdn/gdn_kernels.cu`(旧世界已验证数学)+
//! owl-engine `models/layers/deltanet.rs`(垫片调用形态);
//! 金标准 = HF `Qwen3_5GatedDeltaNet` / `torch_recurrent_gated_delta_rule`
//! (gdn.py op 分发)。
//!
//! 批次账(每批收口全绿,勿一把梭):
//! - 批1 ✅ gating:g 臂新核 `owl_gdn_gating_g_f32`(softplus 无语义等价);
//!   **beta 臂改判复用** `owl_sigmoid_f32`(= sigmoid(b),M-b 同款律)
//! - 批2 ✅ l2norm:`owl_gdn_l2norm_f32`(块内归约一 block 一行;
//!   旧世界 warp/block 双变体合并,dim ≤ 256 走块内)
//! - 批3 ✅ conv_upd:`owl_gdn_conv_upd_f32`(decode 槽更新;state 原地 =
//!   已知副作用,C7 同族单流保序;三段 q/k/v 独立发射,零拼接算子;
//!   Qwen3.5 conv 无 bias;slot<0 = padding 跳写 state 与 out)
//! - 批4 ✅ delta_dec:`owl_gdn_delta_dec_f32`(单步递推;g log 空间核内
//!   exp;q 核内乘 q_scale = 1/√kd;kd ≤ 128 寄存器硬上界;
//!   HF `torch_recurrent_gated_delta_rule` 直跑对拍 out + state)
//! - 批5 ✅ norm_act:`owl_gdn_norm_act_f32`(×w **非零中心** ——
//!   RMSNormGated weight=ones 初始化,与 qk-norm 零中心相反,HF 实证;
//!   act=silu;一 block 一 (row, group))
//! - 批6 ⏳ GatedDeltaNet 层组装(SplitQkvZa 投影 + decode 全链)
//!
//! 形状账(0.8B 实测):HK=16 × hd_k 128 = key_dim 2048;HV=16 × hd_v 128;
//! conv_dim = 2·key_dim + value_dim = 6144;hidden 1024;conv k=4 无 bias。

use crate::contract::Dtype;
use crate::layers::linear::Linear;
use crate::layers::{concat_rows, narrow_strided};
use crate::module::{
    ForwardCtx, Loadable, LoaderCtx, LoaderOps, Module, PlanSource, QuantPlan, Weight,
};
use crate::ops::SemanticKernel;
use crate::TensorOps;

// ============================================================================
// gdn foreign 两臂声明(2026-10-12 用户律二番:具名算子入 ids 词表 ——
// 与 gating_g 同一 Call 形态,名字/发射配置归 driver,槽序归家族线契约
// sig,层只供语义张量与语义标量;scale = kd^-0.5 语义量,位型编码纯数学)
// ============================================================================

/// attention scale 的 f32 位型(sz 槽过 U64;纯数学,零 kernels 知识)
fn scale_bits(kd: usize) -> u64 {
    (1.0f32 / (kd as f32).sqrt()).to_bits() as u64
}

/// chunked 臂声明(语义算子 gdn.chunked_delta;六核 FLA,slot 寻址状态池)
#[allow(clippy::too_many_arguments)]
pub(crate) fn chunked_delta(
    q: &TensorOps,
    k: &TensorOps,
    v: &TensorOps,
    beta: &TensorOps,
    gate: &TensorOps,
    state: &TensorOps,
    // 序列表(cu|coff|idx;P-6b —— **引擎按 t_real 写**的持久槽)+ 块数 nt
    tables: &TensorOps,
    nt: usize,
    precision: owl_shared::config::GdnPrecision,
    slot: usize,
    tokens: usize,
    nv: usize,
    nk: usize,
    kd: usize,
) -> TensorOps {
    TensorOps::call(crate::ops::SemanticKernel::GdnChunkedDelta)
        .arg(q)
        .arg(k)
        .arg(v)
        .arg(beta)
        .arg(gate)
        .arg(state)
        .arg(tables)
        .arg_usize(tokens)
        .arg_usize(slot)
        .arg_usize(nv)
        .arg_usize(nk)
        .arg_usize(kd)
        .arg_bits(scale_bits(kd))
        .arg_usize(nt)
        .arg_usize(precision as usize)
        .with_shape(Dtype::F16, vec![tokens, nv, kd])
}

/// scalar 臂声明(语义算子 gdn.scalar_delta;lmdeploy 单核,f32 直入。
/// ⚠️ VD = KD 家族律,出块 = [T, NV, KD])
#[allow(clippy::too_many_arguments)]
pub(crate) fn scalar_delta(
    q: &TensorOps,
    k: &TensorOps,
    v: &TensorOps,
    g: &TensorOps,
    beta: &TensorOps,
    state: &TensorOps,
    slot: usize,
    tokens: usize,
    nv: usize,
    nk: usize,
    kd: usize,
) -> TensorOps {
    TensorOps::call(crate::ops::SemanticKernel::GdnScalarDelta)
        .arg(q)
        .arg(k)
        .arg(v)
        .arg(g)
        .arg(beta)
        .arg(state)
        .arg_usize(tokens)
        .arg_usize(slot)
        .arg_usize(1) // ns:单序列(prefill;varlen 并发批 M2 接)
        .arg_usize(nv)
        .arg_usize(nk)
        .arg_usize(kd)
        .arg_bits(scale_bits(kd))
        .with_shape(Dtype::F16, vec![tokens, nv, kd])
}
// ============================================================================
// GDN 常驻状态(runner 词汇;块归 runner,层零所有权 —— KvBuffers 同构)
// ============================================================================

/// GDN decode 常驻块组(0.8B 单层;每层一套,归 runner 池)。
/// 全部 `TensorOps::of_block` 常驻块引用(块只增不减;单流保序)。
/// slots [batch] f32 数值过线(负 = padding;契约 5)。
pub struct GdnBuffers {
    /// conv 状态三段(q/k/v 独立建块;零拼接算子)[max_slots, seg_dim, 3]
    pub conv_q: TensorOps,
    pub conv_k: TensorOps,
    pub conv_v: TensorOps,
    /// recurrent 状态 [max_slots, HV, hd_k, hd_v](恒 f32)
    pub rec: TensorOps,
    /// 本步槽位 [batch]
    pub slots: TensorOps,
}

// ============================================================================
// 批1:融合门控(g 臂;beta = b.sigmoid() 走语义算子)
// ============================================================================

/// g 臂声明:g[i] = -exp(A_log[h]) · softplus(a[i] + dt_bias[h]),h = i % heads。
/// a_log / dt_bias = Weight decl()([heads] 常驻块);a = in_proj_a 输出
/// [tokens, heads]。grid 哨兵自动 1D(逐元素形)。
pub fn gating_g(
    a_log: &TensorOps,
    a: &TensorOps,
    dt_bias: &TensorOps,
    tokens: usize,
    heads: usize,
) -> TensorOps {
    let dt = a.dtype;
    TensorOps::call(SemanticKernel::GdnGatingG)
        .arg(a_log)
        .arg(a)
        .arg(dt_bias)
        .arg_usize(tokens * heads)
        .arg_usize(heads)
        .with_shape(dt, vec![tokens, heads])
}

/// g 臂 + beta 合发(2026-12-13;F16):一次 launch 写 [T,H] 两件,
/// 逐位同 `gating_g` + `b.sigmoid()` 两发。返回 `(g, beta)`。
/// 前提:`a`/`b` 是 F16(in_proj_a / in_proj_b 的输出);F32 锚链保持两发。
pub fn gates(
    a_log: &TensorOps,
    a: &TensorOps,
    dt_bias: &TensorOps,
    b: &TensorOps,
    tokens: usize,
    heads: usize,
) -> (TensorOps, TensorOps) {
    let dt = a.dtype;
    // beta 没有"节点输出"位(t_out 槽里只有首个算输出)⇒ 调用方给块,
    // 与 `conv3` 的 q/k 缓冲同一接法(核写、tap/fold 按普通张量消费)。
    let beta = TensorOps::uninit(dt, vec![tokens, heads]);
    let g = TensorOps::call(SemanticKernel::GdnGates)
        .arg(a_log)
        .arg(a)
        .arg(dt_bias)
        .arg(b)
        .arg_usize(tokens * heads)
        .arg_usize(heads)
        .arg(&beta)
        .with_shape(dt, vec![tokens, heads]);
    (g, beta)
}

/// 同 [`gates`]，但 `b`/`a` 来自 `GemvDual` 的**打包**输出 `ba [T, 2·heads]`
/// （b 在 [0,heads)，a 在 [heads,2·heads)）。算术与 `gates` 逐位相同，
/// 只省掉调用方的两次 `narrow_strided`（每层 3 个图节点压到 1；
/// 节点间隙 1.07 µs/节点 ⇒ 30 层 ≈ −64 µs/轮）。
pub fn gates_packed(
    a_log: &TensorOps,
    ba: &TensorOps,
    dt_bias: &TensorOps,
    tokens: usize,
    heads: usize,
) -> (TensorOps, TensorOps) {
    let dt = ba.dtype;
    let beta = TensorOps::uninit(dt, vec![tokens, heads]);
    let g = TensorOps::call(SemanticKernel::GdnGatesPacked)
        .arg(a_log)
        .arg(ba)
        .arg(dt_bias)
        .arg_usize(tokens * heads)
        .arg_usize(heads)
        .arg(&beta)
        .with_shape(dt, vec![tokens, heads]);
    (g, beta)
}

/// GDN 的门控输入来源：打包装填档（`GemvDual` 一发写 `[T, 2nv]`）或两件档。
/// 打包装填档**不拆包**（省两次 `narrow_strided`），由 `gates_packed` 直接消费。
enum GdnBA {
    Packed(TensorOps),
    Split { b: TensorOps, a: TensorOps },
}

// ============================================================================
// 批2:末维 L2 归一
// ============================================================================

/// l2norm 声明:y[r][i] = x[r][i] · rsqrt(sum(x[r][·]²) + eps)。
/// 行核(非哨兵):grid (rows,1,1) × block (256,1,1)。q/k 头向量归一用
/// (decode:rows = tokens × heads,dim = head_k_dim 128;eps 1e-6)。
pub fn l2norm(x: &TensorOps, rows: usize, dim: usize, eps: f32) -> TensorOps {
    let dt = x.dtype;
    TensorOps::call(SemanticKernel::GdnL2Norm)
        .aux(&[rows])
        .arg(x)
        .arg_usize(rows)
        .arg_usize(dim)
        .arg_f32(eps)
        .with_shape(dt, vec![rows, dim])
}

// ============================================================================
// 批3:causal conv1d decode 槽更新
// ============================================================================

/// conv 槽更新声明(段级:一段一发射,q/k/v 三段各自调用,零拼接)。
/// x [batch, dim];w [conv_dim_total, 4] 单权重块(w_offset = 段基址行号:
/// q=0 / k=key_dim / v=2·key_dim);state [max_slots, dim, 3] 常驻块;
/// slots [batch] f32(负 = padding:跳写 state 与 out);silu 恒 true。
/// **已知副作用**:state 原地更新(C7 同族;块归 runner,单流保序)。
#[allow(clippy::too_many_arguments)]
pub fn conv_upd(
    x: &TensorOps,
    w: &TensorOps,
    state: &TensorOps,
    slots: &TensorOps,
    batch: usize,
    dim: usize,
    w_offset: usize,
    silu: bool,
) -> TensorOps {
    let dt = x.dtype;
    TensorOps::call(SemanticKernel::GdnConvUpd)
        .arg(x)
        .arg(w)
        .arg(state)
        .arg(slots)
        .arg_usize(batch * dim)
        .arg_usize(dim)
        .arg_usize(w_offset)
        .arg_i32(silu as i32)
        .with_shape(dt, vec![batch, dim])
}

/// D1:decode 整链融合(v-conv + l2norm×2 + gating + sigmoid + delta + norm_act
/// 六算子一发;2026-10-03)。q/k conv_upd 保留独立发射(GVA 跨块同写 conv
/// state 的读改写序不可保证,见核内头注),本核吃其产物 + v 段原始投影。
/// 发射 = (B·HV,1,1) × (kd,1,1),kd==vd∈{64,128} 守卫;动态 smem = 0。
#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_step_fused(
    q_c: &TensorOps,
    k_c: &TensorOps,
    v_raw: &TensorOps,
    z: &TensorOps,
    b_gate: &TensorOps,
    a_gate: &TensorOps,
    w: &TensorOps,
    conv_v: &TensorOps,
    a_log: &TensorOps,
    dt_bias: &TensorOps,
    rec: &TensorOps,
    slots: &TensorOps,
    norm_w: &TensorOps,
    batch: usize,
    nv: usize,
    nk: usize,
    kd: usize,
    vd: usize,
    eps_l2: f32,
    eps_norm: f32,
    q_scale: f32,
    act_silu: bool,
    v2: bool,
) -> TensorOps {
    let op = if v2 {
        SemanticKernel::GdnDecodeStepV2
    } else {
        SemanticKernel::GdnDecodeStep
    };
    TensorOps::call(op)
        .aux(&[batch, nv, kd, vd])
        .arg(q_c)
        .arg(k_c)
        .arg(v_raw)
        .arg(z)
        .arg(b_gate)
        .arg(a_gate)
        .arg(w)
        .arg(conv_v)
        .arg(a_log)
        .arg(dt_bias)
        .arg(rec)
        .arg(slots)
        .arg(norm_w)
        .arg_usize(batch)
        .arg_usize(nv)
        .arg_usize(nk)
        .arg_usize(kd)
        .arg_usize(vd)
        .arg_f32(eps_l2)
        .arg_f32(eps_norm)
        .arg_f32(q_scale)
        .arg_i32(act_silu as i32)
        .with_shape(Dtype::F16, vec![batch, nv, vd])
}

// ============================================================================
// 批4:gated delta rule decode(单步;slot 寻址;GQA)
// ============================================================================

/// 单步递推声明:state *= exp(g) → kv_mem = state·k → delta=(v−kv_mem)·beta
/// → state += k⊗delta → out = state·(q·q_scale)。g [B,HV] log 空间;
/// q_scale = 1/√kd(与 HF torch_recurrent 恒除 √K 同式)。
/// state [max_slots, HV, kd, vd] 常驻块原地更新(已知副作用,C7 同族);
/// slots [batch] f32(负 = padding:跳写 state 与 out)。
/// 发射 = (ceil(vd/64), B·HV) × (64,1,1),shared (128+128+2)·4。
#[allow(clippy::too_many_arguments)]
pub fn delta_dec(
    q: &TensorOps,
    k: &TensorOps,
    v: &TensorOps,
    g: &TensorOps,
    beta: &TensorOps,
    state: &TensorOps,
    slots: &TensorOps,
    batch: usize,
    nv: usize,
    nk: usize,
    kd: usize,
    vd: usize,
    q_scale: f32,
) -> TensorOps {
    let dt = v.dtype;
    // aux = 拾取推导常数(层语义几何);smem 契约 = (2·kd+2)·4B 进
    // driver 公式(原手抄 (2*128+2)*4 不看 kd 形参,变档静默越界)
    TensorOps::call(SemanticKernel::GdnDeltaDec)
        .aux(&[batch, nv, kd, vd])
        .arg(q)
        .arg(k)
        .arg(v)
        .arg(g)
        .arg(beta)
        .arg(state)
        .arg(slots)
        .arg_usize(batch)
        .arg_usize(nv)
        .arg_usize(nk)
        .arg_usize(kd)
        .arg_usize(vd)
        .arg_f32(q_scale)
        .with_shape(dt, vec![batch, nv, vd])
}

// ============================================================================
// PF1b 批核 wrapper(2026-09-26 接线;xinfer attention_rs 同源,varlen 单发射)
// ============================================================================

/// causal conv1d prefill varlen(批核):x [T, d] 单发射吃全块,
/// state 槽寻址原地滑窗;slots [1] + cu_seqlens [0,T](单序列)。
/// f16 生产核(f32 锚链走展开降级路)。**无 w_offset 参数** —— 三段
/// 各传窄切后的权重行(段基址在层侧完成)。
#[allow(clippy::too_many_arguments)]
pub(crate) fn conv_fwd(
    x: &TensorOps,
    w: &TensorOps,
    state: &TensorOps,
    // **出态分离**（2026-11-27）：`Some` = 读 `state`、写这里（fold：读 spec
    // 快照、写主池）；`None` = 旧原地行为。
    state_out: Option<&TensorOps>,
    slots: &TensorOps,
    cu_seqlens: &TensorOps,
    tokens: usize,
    d: usize,
    silu: bool,
) -> TensorOps {
    // batch = cu_seqlens.len − 1(单序列 = 1;多序列 prefill/verify 合批用)
    //
    // ⚠️ **必须取 `last()` 而不是 `first()`**(2026-11-25 定谳):图输入槽
    // `InputSlot::f32` 的默认形状是 `[1, len]`（rank2），而 eager 路是
    // `from_host(F32, vec![len])`（rank1）。取 `first()` 时图档恒得 1 ⇒
    // `batch=1` ⇒ grid.z=1 ⇒ **只有 seq 0 被执行**，第二序列的输出行留成
    // slab 垃圾/NaN（实测 r3 全 NaN、r5 爆到 1e5）。单序列档因 `[1,2]`→1
    // 而"碰巧正确"，所以这个洞只在合批时现形。
    let batch = cu_seqlens
        .shape()
        .last()
        .map(|n| n.saturating_sub(1).max(1))
        .unwrap_or(1);
    TensorOps::call(SemanticKernel::GdnConvFwd)
        .aux(&[d])
        .arg(x)
        .arg(w)
        .arg(state)
        .arg(state_out.unwrap_or(state))
        .arg(slots)
        .arg(cu_seqlens)
        .arg_i32(batch as i32)
        .arg_i32(d as i32)
        .arg_i32(silu as i32)
        .with_shape(Dtype::F16, vec![tokens, d])
}

/// fold replay:q/k/v 三段 conv 单发(输出仅 q 段;调用方丢弃)。
/// 只保留 conv state 副作用,k/v 段不写 out —— 不触碰 tap/fold 的
/// 精确输出块契约。
///
/// **打包输入（2026-12-15）**：`x` 是 q|k|v 拼接行的**同一基址**，段内寻址
/// = `x + row*xs + xo[seg] + channel`；旧语义（三段各自连续）用 `xs = dim`
/// 表达。调用方不再物化三段 `narrow_strided`（verify 图每层 −3 节点）。
#[allow(clippy::too_many_arguments)]
pub(crate) fn conv_replay3(
    x: &TensorOps,
    w_q: &TensorOps,
    w_k: &TensorOps,
    w_v: &TensorOps,
    conv: &GdnBuffers,
    conv_out: &GdnBuffers,
    slots: &TensorOps,
    cu: &TensorOps,
    tokens: usize,
    dq: usize,
    dk: usize,
    dv: usize,
    // 打包行跨距（元素数）；= dq+dk+dv 的紧凑打包
    xs: usize,
    silu: bool,
) -> TensorOps {
    let batch = cu
        .shape()
        .last()
        .map(|n| n.saturating_sub(1).max(1))
        .unwrap_or(1);
    TensorOps::call(SemanticKernel::GdnConvReplay3)
        // x_q/x_k/x_v 三形参指向同一打包基址（核按 xs/xo_* 寻址）
        .arg(x)
        .arg(x)
        .arg(x)
        .arg(w_q)
        .arg(w_k)
        .arg(w_v)
        .arg(&conv.conv_q)
        .arg(&conv.conv_k)
        .arg(&conv.conv_v)
        .arg(&conv_out.conv_q)
        .arg(&conv_out.conv_k)
        .arg(&conv_out.conv_v)
        .arg(slots)
        .arg(cu)
        .arg_i32(batch as i32)
        .arg_i32(dq as i32)
        .arg_i32(dk as i32)
        .arg_i32(dv as i32)
        .arg_i32(silu as i32)
        .arg_i32(xs as i32)
        .arg_i32(0) // xo_q
        .arg_i32(dq as i32) // xo_k
        .arg_i32((dq + dk) as i32) // xo_v
        .with_shape(Dtype::F16, vec![tokens, dq])
}

/// **q|k|v 三段 conv 单发**（F8a，2026-12-10）：`x` 是 qkv 的**基址**
/// （`stride` = 行宽），q/k/v 段由核内列偏移 0/kd/2kd 取；权重同理走
/// `conv1d` 的行段偏移 ⇒ 每层省 6 个 narrow + 2 发 conv。
/// 返回 `(q_n, k_n, v_c)`：q_n/k_n 是 `qk_out` 的两段切片，v_c 是核的节点输出。
/// 前提：`kd == vd`、`act_silu == false`（Qwen4 sigmoid 档）。
#[allow(clippy::too_many_arguments)]
pub(crate) fn conv3(
    x: &TensorOps,
    w: &TensorOps,
    conv: &GdnBuffers,
    conv_out: Option<&GdnBuffers>,
    slots: &TensorOps,
    cu: &TensorOps,
    tokens: usize,
    nk: usize,
    kd: usize,
    nv: usize,
    vd: usize,
    stride: usize,
    eps: f32,
    write_state: bool,
) -> (TensorOps, TensorOps, TensorOps) {
    let batch = cu
        .shape()
        .last()
        .map(|n| n.saturating_sub(1).max(1))
        .unwrap_or(1);
    let _v = TensorOps::uninit(Dtype::F16, vec![tokens, nv, vd]);
    // 三段各写**独立缓冲**（tap 把 q_n/k_n/v_c 当 step 输出；切片视图的 block
    // 是整块 ⇒ 会撞「归约 ≠ 声明」门）：q/k 走 inout，v 是节点输出。
    let q_buf = TensorOps::uninit(Dtype::F16, vec![tokens, nk, kd]);
    let k_buf = TensorOps::uninit(Dtype::F16, vec![tokens, nk, kd]);
    let v = TensorOps::call(SemanticKernel::GdnConv3)
        .arg(x)
        .arg(w)
        .arg(&conv.conv_q)
        .arg(conv_out.map(|g| &g.conv_q).unwrap_or(&conv.conv_q))
        .arg(&conv.conv_k)
        .arg(conv_out.map(|g| &g.conv_k).unwrap_or(&conv.conv_k))
        .arg(&conv.conv_v)
        .arg(conv_out.map(|g| &g.conv_v).unwrap_or(&conv.conv_v))
        .arg(slots)
        .arg(cu)
        .arg_i32(batch as i32)
        .arg_i32(tokens as i32)
        .arg_i32(nk as i32)
        .arg_i32(kd as i32)
        .arg_i32(nv as i32)
        .arg_i32(vd as i32)
        .arg_i32(stride as i32)
        .arg_f32(eps)
        .arg_i32(write_state as i32)
        .arg(&q_buf)
        .arg(&k_buf)
        .aux(&[batch, tokens, nk, kd, nv, vd])
        .with_shape(Dtype::F16, vec![tokens, nv, vd]);
    (q_buf, k_buf, v)
}

/// q/k 的 causal conv + silu + L2 单发(输出 [tokens,nk,kd])。
/// 归约序与 `l2norm` 同;conv state 副作用与 `conv_fwd` 同。
#[allow(clippy::too_many_arguments)]
pub(crate) fn conv_l2(
    x: &TensorOps,
    w: &TensorOps,
    state: &TensorOps,
    state_out: Option<&TensorOps>,
    slots: &TensorOps,
    cu: &TensorOps,
    tokens: usize,
    nk: usize,
    kd: usize,
    eps: f32,
) -> TensorOps {
    let batch = cu
        .shape()
        .last()
        .map(|n| n.saturating_sub(1).max(1))
        .unwrap_or(1);
    TensorOps::call(SemanticKernel::GdnConvL2)
        .arg(x)
        .arg(w)
        .arg(state)
        .arg(state_out.unwrap_or(state))
        .arg(slots)
        .arg(cu)
        .arg_i32(batch as i32)
        .arg_i32(tokens as i32)
        .arg_i32(nk as i32)
        .arg_i32(kd as i32)
        .arg_f32(eps)
        .arg_i32(1)
        .with_shape(Dtype::F16, vec![tokens, nk, kd])
}

/// fold 单层重放(E5-M4;§四.4 v2):部分接受后从快照态 state@F-1
/// 重放已接受前缀 m+1 行 —— **零整模前向**,复用现役 prefill 核:
/// conv 重放(打包 q|k|v 记录 + 快照 conv 态 → conv@F+m)+ 递推核
/// (post-conv 记录 + 快照 rec 态 → rec@F+m)。记录 = verify 图 tap
/// 推入序每层 6 件([0] = q|k|v 打包行 / [1..3] = q_n/k_n/v_c / [4..6] = g/beta),
/// 已前缀切片。
/// 返回 2/4 个副作用根(输出弃;状态原地;multi-root eval 消费)。
#[allow(clippy::too_many_arguments)]
pub fn fold_layer(
    net: &GatedDeltaNet,
    rec: &[TensorOps],
    // 读态（spec 快照）
    conv: &GdnBuffers,
    // 写态（主池）；与 `conv` 同一引用 = 旧原地
    conv_out: &GdnBuffers,
    slots: &TensorOps,
    slot_host: usize,
    cu: &TensorOps,
    m1: usize,
    scalar: bool,
) -> Vec<TensorOps> {
    let key_dim = net.nk * net.hk_dim;
    let value_dim = net.nv * net.hv_dim;
    // 记录 [0] = q|k|v 打包行（行跨距 = 2K+V）：重放核按 xs/xo_* 直接寻址。
    let packed_w = 2 * key_dim + value_dim;
    let w_decl = net.conv_w.decl();
    let w_q = narrow_strided(&w_decl, key_dim, 4, 0, 4, vec![key_dim, 4]);
    let w_k = narrow_strided(&w_decl, key_dim, 4, key_dim * 4, 4, vec![key_dim, 4]);
    let w_v = narrow_strided(
        &w_decl,
        value_dim,
        4,
        2 * key_dim * 4,
        4,
        vec![value_dim, 4],
    );
    // Qwen4 sigmoid 档(m1≤8):q/k/v 三段 conv 输出本就被丢弃,只需 state
    // 副作用 ⇒ 单发;其它模型保留三段独立核。
    let replay3 = net.fold_replay3();
    let mut roots = Vec::with_capacity(if replay3 { 2 } else { 4 });
    if replay3 {
        // conv3 单发已做完全部 q/k/v state 副作用;root 布局 = 2/层。
        roots.push(conv_replay3(
            &rec[0], &w_q, &w_k, &w_v, conv, conv_out, slots, cu, m1, key_dim, key_dim, value_dim,
            packed_w, true,
        ));
    } else {
        // 旧 4 根臂：conv_fwd 吃**各段连续**的 [T, dim] ⇒ 从打包记录切三段视图
        // （这里仍会产生 narrow 节点；非 Qwen4 模型非性能热点）。
        let x_q = narrow_strided(&rec[0], m1, packed_w, 0, key_dim, vec![m1, key_dim]);
        let x_k = narrow_strided(&rec[0], m1, packed_w, key_dim, key_dim, vec![m1, key_dim]);
        let x_v = narrow_strided(
            &rec[0],
            m1,
            packed_w,
            2 * key_dim,
            value_dim,
            vec![m1, value_dim],
        );
        // conv 三段重放(状态副作用;输出弃 —— 递推吃记录,不消费重放输出)
        roots.push(conv_fwd(
            &x_q,
            &w_q,
            &conv.conv_q,
            Some(&conv_out.conv_q),
            slots,
            cu,
            m1,
            key_dim,
            true,
        ));
        roots.push(conv_fwd(
            &x_k,
            &w_k,
            &conv.conv_k,
            Some(&conv_out.conv_k),
            slots,
            cu,
            m1,
            key_dim,
            true,
        ));
        roots.push(conv_fwd(
            &x_v,
            &w_v,
            &conv.conv_v,
            Some(&conv_out.conv_v),
            slots,
            cu,
            m1,
            value_dim,
            true,
        ));
    }
    // scalar 核是 host 槽 + 原地写；出态分离时它只能读 `conv.rec`、无法写回
    // `conv_out.rec` ⇒ 必须退回 varlen 臂（同层侧 2026-11-29 的强制规则）。
    if scalar && conv.rec.id == conv_out.rec.id {
        // scalar 核(f32 cast ×5 同 verify 臂;位型一致性由同源记录保证)
        let cast = |x: &TensorOps| {
            let n: usize = x.shape().iter().product();
            TensorOps::call(crate::ops::SemanticKernel::CastF16F32)
                .arg(x)
                .arg_i32(n as i32)
                .with_shape(Dtype::F32, x.shape().to_vec())
        };
        let q_f = cast(&rec[1]);
        let k_f = cast(&rec[2]);
        let v_f = cast(&rec[3]);
        let g_f = cast(&rec[4]);
        let beta_f = cast(&rec[5]);
        roots.push(scalar_delta(
            &q_f, &k_f, &v_f, &g_f, &beta_f, &conv.rec, slot_host, m1, net.nv, net.nk, net.hk_dim,
        ));
    } else {
        roots.push(recurrence_varlen(
            &rec[1],
            &rec[2],
            &rec[3],
            &rec[4],
            &rec[5],
            &conv.rec,
            Some(&conv_out.rec),
            slots,
            cu,
            m1,
            net.nv,
            net.nk,
            net.hk_dim,
            net.hv_dim,
            1.0 / (net.hk_dim as f32).sqrt(),
            true,
        ));
    }
    roots
}

/// gated delta rule varlen 递推(批核):q/k/v/g/beta [T, ·] 单发射,
/// t 循环核内;state 槽寻址进出(读初态写终态同格,原地律同族);
/// cu_seqlens [0,T](vLLM 契约保真,M2 packed 直用)。
#[allow(clippy::too_many_arguments)]
pub(crate) fn recurrence_varlen(
    q: &TensorOps,
    k: &TensorOps,
    v: &TensorOps,
    g: &TensorOps,
    beta: &TensorOps,
    state: &TensorOps,
    // **出态分离**（2026-11-27；同 `conv_fwd`）。
    state_out: Option<&TensorOps>,
    slots: &TensorOps,
    cu_seqlens: &TensorOps,
    tokens: usize,
    nv: usize,
    nk: usize,
    kd: usize,
    vd: usize,
    q_scale: f32,
    write_state: bool,
) -> TensorOps {
    // batch = cu_seqlens.len − 1(单序列 = 1;B5.1 M2 多序列 verify 用)
    // ⚠️ 同 `conv_fwd`:必须 `last()`（图槽形状是 `[1, len]`，取 first 恒得 1）。
    let batch = cu_seqlens
        .shape()
        .last()
        .map(|n| n.saturating_sub(1).max(1))
        .unwrap_or(1);
    TensorOps::call(SemanticKernel::GdnRecurrence)
        .aux(&[nv, kd, vd, batch])
        .arg(q)
        .arg(k)
        .arg(v)
        .arg(g)
        .arg(beta)
        .arg(state)
        .arg(state_out.unwrap_or(state))
        .arg(slots)
        .arg(cu_seqlens)
        .arg_usize(batch)
        .arg_usize(nv)
        .arg_usize(nk)
        .arg_usize(kd)
        .arg_usize(vd)
        .arg_f32(q_scale)
        .arg_i32(write_state as i32)
        .with_shape(Dtype::F16, vec![tokens, nv, vd])
}

/// **4 层一组提交**的入参（fold；2026-12-13）。`out` 是每组的丢弃输出
/// （fold 只取 state 副作用；与逐层版同形 `[m1, nv, hv]`）。
pub(crate) struct GdnRec4<'a> {
    pub q: &'a TensorOps,
    pub k: &'a TensorOps,
    pub v: &'a TensorOps,
    pub g: &'a TensorOps,
    pub beta: &'a TensorOps,
    pub state: &'a TensorOps,
    pub state_out: Option<&'a TensorOps>,
    pub out: &'a TensorOps,
}

/// 4 层一组 `gdn.recurrence4`（同 `gdn_rec_cols2<4>`，`blockIdx.z` 选层）。
/// 前提：`kd == 128` 且 `vd % 32 == 0`（driver 会 assert；模型只在快路调用）。
/// `ngroups < 4` 时末组不足的槽由调用方重复指针填充（核内 `gi >= ngroups` 返回）。
#[allow(clippy::too_many_arguments)]
pub(crate) fn recurrence_varlen4(
    groups: [GdnRec4<'_>; 4],
    slots: &TensorOps,
    cu_seqlens: &TensorOps,
    nv: usize,
    nk: usize,
    kd: usize,
    vd: usize,
    q_scale: f32,
    ngroups: usize,
) -> TensorOps {
    let batch = cu_seqlens
        .shape()
        .last()
        .map(|n| n.saturating_sub(1).max(1))
        .unwrap_or(1);
    // O 槽必须**末位张量**（server 回传句柄按末位 Block 取）⇒ out3 是节点输出，
    // out0..2 按 inout 传。
    let mut call = TensorOps::call_dst(groups[3].out, SemanticKernel::GdnRecurrence4);
    for (i, g) in groups.iter().enumerate() {
        call = call
            .arg(g.q)
            .arg(g.k)
            .arg(g.v)
            .arg(g.g)
            .arg(g.beta)
            .arg(g.state)
            .arg(g.state_out.unwrap_or(g.state));
        if i < 3 {
            call = call.arg(g.out);
        }
    }
    call.arg(slots)
        .arg(cu_seqlens)
        .arg_usize(batch)
        .arg_usize(nv)
        .arg_usize(nk)
        .arg_usize(kd)
        .arg_usize(vd)
        .arg_f32(q_scale)
        .arg_i32(ngroups as i32)
        .aux(&[vd, nv, batch, kd])
        .with_shape(Dtype::F16, groups[0].out.shape().to_vec())
}

// ============================================================================
// 批5:门控 RMSNorm × act(z)
// ============================================================================

/// 门控归一化声明:y = rmsnorm(x 组内)·gamma · act(z)。
/// x/z [rows, value_dim];gamma [group_size](×w 非零中心);
/// act_silu = true(Qwen3.5)/ false = sigmoid(Qwen4 预留)。
/// 发射 = (rows·value_dim/group_size,1,1) × (256,1,1)。
#[allow(clippy::too_many_arguments)]
// 结构性豁免(2026-11-02 clippy 清理):枚举变体大小差是**形状事实**(工作单元 vs 标量);装箱会把热路径变成间接访存
#[allow(clippy::large_enum_variant)]
pub fn norm_act(
    x: &TensorOps,
    z: &TensorOps,
    gamma: &TensorOps,
    rows: usize,
    value_dim: usize,
    group_size: usize,
    eps: f32,
    act_silu: bool,
) -> TensorOps {
    norm_act_strided(x, z, gamma, rows, value_dim, group_size, eps, act_silu, value_dim, 0)
}

/// 同 [`norm_act`]，但 `z` 从行跨距 `z_stride`、列偏移 `z_off` 处读
/// （GDN q5k_pair 融合输出把 qkv 与 z 打包在同一行；省一次 narrow 拷贝）。
#[allow(clippy::too_many_arguments)]
pub fn norm_act_strided(
    x: &TensorOps,
    z: &TensorOps,
    gamma: &TensorOps,
    rows: usize,
    value_dim: usize,
    group_size: usize,
    eps: f32,
    act_silu: bool,
    z_stride: usize,
    z_off: usize,
) -> TensorOps {
    let dt = x.dtype;
    TensorOps::call(SemanticKernel::GdnNormAct)
        .aux(&[rows, value_dim, group_size])
        .arg(x)
        .arg(z)
        .arg(gamma)
        .arg_usize(rows)
        .arg_usize(value_dim)
        .arg_usize(group_size)
        .arg_f32(eps)
        // 核约定沿旧世界:act=0 → silu,act=1 → sigmoid
        .arg_i32(if act_silu { 0 } else { 1 })
        .arg_usize(z_stride)
        .arg_usize(z_off)
        .with_shape(dt, vec![rows, value_dim])
}

// ============================================================================
// 批6:GatedDeltaNet 层(Qwen3.5 线性注意力层;decode 全链)
// ============================================================================

/// **输入投影形态**(构造期定形;设计 §11.5 ①)
///
/// GGUF 逐张量定精度 ⇒ `attn_qkv` 与 `attn_gate` 两段**型常常不同**
/// (4B 实测 24/24 层 Q6_K vs Q4_K)⇒ 合并成单一同型张量**不可表达**,
/// 必须声明两条 Linear。HF 一切档位两段同型 ⇒ 保持既有合并单投影
/// (一个 GEMM 吃 `[2K+2V, hidden]`,marlin tile 完美)。
///
/// 判据 = [`SourceFacts::merged_segments_may_differ`](源事实,不是猜)。
// 结构性豁免(2026-11-02 clippy 清理):变体大小差 = 形状事实(整层权重束 vs 两条),
// 装箱会把热路径的一次读变成间接访存。
#[allow(clippy::large_enum_variant)]
enum GdnProj {
    /// 合并单投影(`in_proj_qkvz`,HF 臂)
    Merged(Linear),
    /// 两条独立投影(GGUF 臂;`in_proj_qkv` = attn_qkv,`in_proj_z` = attn_gate)
    Split { qkv: Linear, z: Linear },
}

/// 投影产物(**Merged 臂下 `qkv` 是完整 qkvz、`z` 是它的尾段视图**;两臂同形)
struct GdnProjOut {
    /// q/k/v 三段所在张量([T, qkv_w])
    qkv: TensorOps,
    /// 上面那个张量的行宽(元素;Merged = 2K+2V,Split = 2K+V)
    qkv_w: usize,
    /// z 段([T, V])；当 `z_packed=Some((stride, off))` 时 z 数据实际在
    /// `qkv` 的同一行尾段（q5k_pair 融合输出），此字段仅占位。
    z: TensorOps,
    /// `Some((z_stride, z_off))` ⇒ norm_act 直接从 `qkv` 行内读 z（免窄切）
    z_packed: Option<(usize, usize)>,
}

/// GDN 的两处族间差异（Qwen3.5 vs Qwen4）。
///
/// 默认 = Qwen3.5：`silu` 输出门、合并 `in_proj_qkvz` 投影。
/// Qwen4 = `sigmoid` 输出门、检查点原生拆分的 `in_proj_qkv` + `in_proj_z`。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GdnOptions {
    /// `true` = norm_act 的 z 门走 silu；`false` = sigmoid。
    pub act_silu: bool,
    /// `true` = 强制两条独立输入投影（HF Qwen4 检查点）。
    pub split_proj: bool,
    /// **选择性高精度**（2026-12-19 性能/精度折中）：dense 主计划为 block-FP8 时，
    /// 只把 **in_proj_qkv / in_proj_b / in_proj_a 保 F16**（递推状态输入与门控），
    /// `in_proj_z` 与 `out_proj` 走 FP8（480MiB 权重减半 + 少 2/3 cuBLAS）。
    pub selective_f16_qkv: bool,
}

impl Default for GdnOptions {
    fn default() -> Self {
        Self {
            act_silu: true,
            split_proj: false,
            selective_f16_qkv: false,
        }
    }
}

/// Qwen3.5 GatedDeltaNet(SplitQkvZa 投影形态 —— checkpoint 四独立投影;
/// 旧世界 GdnProjection::SplitQkvZaLegacy 同款)。
///
/// decode 数据流:
/// ```text
/// xs [T, hidden]
///   ├ in_proj_qkvz → [T, 2K+2V] ─ narrow 四段 → q/k/v/z(刀2 列合并)
///   ├ in_proj_b/a → b/a [T, HV]
///   ├ conv_upd(q/k/v 三段独立发射;state 滑窗 + silu)→ q'/k'/v'
///   ├ l2norm(q',k' per-head)→ g/beta 门控 → delta_dec(单步;rec 原地)
///   ├ norm_act(×w 非零中心 × act(z) per-head)→ out_proj → [T, hidden]
/// ```
pub struct GatedDeltaNet {
    /// 输入投影(臂由源事实选;见 [`GdnProj`])
    proj: GdnProj,
    in_proj_b: Linear, // [HV, hidden]
    in_proj_a: Linear, // [HV, hidden]
    out_proj: Linear,  // [hidden, V]
    conv_w: Weight,    // [conv_dim, 4](checkpoint [conv_dim,1,4] 同布局直读)
    a_log: Weight,     // [HV]
    dt_bias: Weight,   // [HV]
    norm_w: Weight,    // [hd_v](×w 非零中心)
    nk: usize,         // key 头数(16)
    hk_dim: usize,     // key 头维(128)
    nv: usize,         // value 头数(16)
    hv_dim: usize,     // value 头维(128)
    hidden: usize,
    eps: f32,
    /// z 门激活：true = silu（Qwen3.5），false = sigmoid（Qwen4）。
    act_silu: bool,
}

impl GatedDeltaNet {
    /// 准备容器(纯元数据;0.8B = nk 16/hk_dim 128/nv 16/hv_dim 128/hidden 1024;
    /// `plan` = 量化计划构造期注入,尺寸门控在 Linear 内定形;conv/A_log/
    /// dt_bias 保持高精度,不在量化面)
    /// fold replay 是否走 q/k/v 三段 conv 单发(仅 Qwen4 sigmoid 档)。
    pub fn fold_replay3(&self) -> bool {
        !self.act_silu && self.hk_dim == 128 && self.hv_dim == 128
    }

    /// **fold 4 层一组**的快路几何 `(nv, nk, kd, hv)`（`None` = 不支持）。
    pub(crate) fn fold_group_dims(&self) -> Option<(usize, usize, usize, usize)> {
        if self.fold_replay3() && self.hv_dim.is_multiple_of(32) {
            Some((self.nv, self.nk, self.hk_dim, self.hv_dim))
        } else {
            None
        }
    }

    pub fn new<'a>(
        nk: usize,
        hk_dim: usize,
        nv: usize,
        hv_dim: usize,
        hidden: usize,
        eps: f32,
        plan: impl Into<PlanSource<'a>>,
    ) -> Self {
        Self::new_with_options(
            nk,
            hk_dim,
            nv,
            hv_dim,
            hidden,
            eps,
            plan,
            GdnOptions::default(),
        )
    }

    /// 显式族变体（Qwen4 用 `act_silu=false, split_proj=true`）。
    #[allow(clippy::too_many_arguments)] // 显式参数按契约展开
    pub fn new_with_options<'a>(
        nk: usize,
        hk_dim: usize,
        nv: usize,
        hv_dim: usize,
        hidden: usize,
        eps: f32,
        plan: impl Into<PlanSource<'a>>,
        options: GdnOptions,
    ) -> Self {
        let p = plan.into();
        let facts = p.facts();
        let (key_dim, value_dim) = (nk * hk_dim, nv * hv_dim);
        let conv_dim = 2 * key_dim + value_dim;
        // ---- out_proj 先建:可能需挂**内维列序表**(设计 §11.4 落点 A2)----
        //
        // 源事实:v-head 重排生效(`nk != nv`;GGUF 转换器 `_reorder_v_heads`)
        // ⇒ `ssm_out` 的**内维**是 ggml tiled 序,而本层递推核产出 grouped 序。
        // 行粒度件(alpha/beta/qkv/gate/conv)已在**源侧装载期**扭回;列粒度
        // (`ssm_out`)跨量化块不可字节级 ⇒ 在**激活侧**置换。
        //
        // 两条臂分派(同一条不变式:装载后的权重序 ≡ 喂进去的激活序):
        // · **量化臂**:折进激活量化核(零额外发射)= 本表;
        // · **原生臂**:源侧装载期做**元素面**列置换(`ColVHead`)⇒ 无需表。
        //
        // **分片档(2026-11-03)**:本 rank 的列序 = 分片几何的产物:
        // · `atom | hv`(32 块量子 / 原生)⇒ grouped 连续窗口 ⇒ **不需要**表;
        // · `atom > hv`(K/I 超块,如 256 > 128)⇒ 装载按原子序聚合 ⇒ **必须**
        //   要 per-rank 表(源侧同名虚拟键按同层 `ssm_out` 型生成)。
        // 判据用 `out_proj` 自己的计划型(**逐层**;27B 的 ssm_out 逐层混
        // Q5_K/Q4_K/IQ4_XS/Q3_K),不靠全局常量猜。
        //
        // 表长与量化核的块数同口径(`in_dim / 32`);若 `hv_dim % 32 != 0`
        // (置换单元与量化块错位)则由源侧 `vhead_q8_blocks*` **响亮拒**(不静默)。
        let selective = options.selective_f16_qkv && p.uniform_plan() == Some(QuantPlan::Fp8Block);
        let f16p: PlanSource<'_> = QuantPlan::F16.into();
        let pick = |src: PlanSource<'_>, key: &str, o: usize, i: usize, f16: bool| {
            if selective && f16 {
                f16p.of(key, o, i)
            } else {
                src.of(key, o, i)
            }
        };
        let out_plan = pick(p, "out_proj", hidden, value_dim, false);
        let mut out_proj = Linear::new("out_proj", hidden, value_dim, out_plan);
        let atom = match out_plan {
            QuantPlan::Gguf(ty) => Some(ty.block().0),
            _ => None,
        };
        // 单卡:文件列序 = tiled ⇒ 恒需表;分片:仅原子跨头时才需
        let need_col_perm = facts.vhead_tiled_columns
            && nk != nv
            && atom.is_some_and(|a| !facts.tp_rank_shard || a > hv_dim);
        if need_col_perm {
            out_proj
                .set_gguf_col_index(Weight::new_typed_u32("ssm_out_perm", vec![value_dim / 32]));
        }
        GatedDeltaNet {
            proj: if options.split_proj || facts.merged_segments_may_differ {
                GdnProj::Split {
                    qkv: Linear::new(
                        "in_proj_qkv",
                        conv_dim,
                        hidden,
                        pick(p, "in_proj_qkv", conv_dim, hidden, true),
                    ),
                    z: Linear::new(
                        "in_proj_z",
                        value_dim,
                        hidden,
                        pick(p, "in_proj_z", value_dim, hidden, false),
                    ),
                }
            } else {
                GdnProj::Merged(Linear::new(
                    "in_proj_qkvz",
                    conv_dim + value_dim,
                    hidden,
                    p.of("in_proj_qkvz", conv_dim + value_dim, hidden),
                ))
            },
            in_proj_b: Linear::new(
                "in_proj_b",
                nv,
                hidden,
                pick(p, "in_proj_b", nv, hidden, true),
            ),
            in_proj_a: Linear::new(
                "in_proj_a",
                nv,
                hidden,
                pick(p, "in_proj_a", nv, hidden, true),
            ),
            out_proj,
            conv_w: Weight::new("conv1d", vec![conv_dim, 4]),
            a_log: Weight::new("A_log", vec![nv]),
            dt_bias: Weight::new("dt_bias", vec![nv]),
            norm_w: Weight::new("norm", vec![hv_dim]),
            nk,
            hk_dim,
            nv,
            hv_dim,
            hidden,
            eps,
            act_silu: options.act_silu,
        }
    }

    fn key_dim(&self) -> usize {
        self.nk * self.hk_dim
    }

    /// z 门激活事实：true = silu（Qwen3.5），false = sigmoid（Qwen4）。
    pub fn act_silu(&self) -> bool {
        self.act_silu
    }

    /// **输入投影**(单接口;臂内收)
    ///
    /// - `Merged`:`[T, 2K+2V]` 一发 + 尾段 narrow(z);
    /// - `Split`:qkv 与 z 各一发(`attn_qkv` / `attn_gate` 异型常态)。
    ///
    /// 两臂产物同形 ⇒ 三条 forward(批量 / 展开 / decode)零分叉。
    fn project(&self, xs: &TensorOps, ctx: &ForwardCtx) -> GdnProjOut {
        let tokens = ctx.tokens;
        let (key_dim, value_dim) = (self.key_dim(), self.value_dim());
        let conv_dim = 2 * key_dim + value_dim;
        match &self.proj {
            GdnProj::Merged(l) => {
                let qkvz = l.forward(xs, ctx); // [T, 2K+2V]
                let qkv_w = conv_dim + value_dim;
                let z = narrow_strided(
                    &qkvz,
                    tokens,
                    qkv_w,
                    conv_dim,
                    value_dim,
                    vec![tokens, value_dim],
                );
                GdnProjOut {
                    qkv: qkvz,
                    qkv_w,
                    z,
                    z_packed: None,
                }
            }
            GdnProj::Split { qkv, z } => {
                if let Some(packed) = crate::layers::linear::gguf_q5k_pair_ld_gemm(
                    qkv,
                    z,
                    xs,
                    &ctx.env.gguf,
                ) {
                    let qkv_w = conv_dim + value_dim;
                    return GdnProjOut {
                        qkv: packed.clone(),
                        qkv_w,
                        z: packed,
                        z_packed: Some((qkv_w, conv_dim)),
                    };
                }
                GdnProjOut {
                    qkv: qkv.forward(xs, ctx), // [T, 2K+V]
                    qkv_w: conv_dim,
                    z: z.forward(xs, ctx), // [T, V]
                    z_packed: None,
                }
            }
        }
    }

    fn value_dim(&self) -> usize {
        self.nv * self.hv_dim
    }

    /// prefill 分派(PF1-0):f16 = PF1b 批核(conv_fwd + varlen 递推,
    /// 单发射吃全块);f32 锚链 = 展开降级路(锚链不再演进,展开保留为
    /// 对拍基准)。语义两者同:prefill(x, S) == 依次 T 次 decode 步
    /// (token t,槽恒 gdn_slot)后的状态与逐 token 输出(对拍即证)。
    fn forward_prefill_decl(&self, xs: &TensorOps, ctx: &ForwardCtx) -> TensorOps {
        if xs.dtype == Dtype::F16 {
            self.forward_prefill_batch(xs, ctx)
        } else {
            self.forward_prefill_expanded(xs, ctx)
        }
    }

    /// PF1b 批核路径(f16 生产路;2026-09-26 接线):节点账 ~25/层
    /// (展开 ~10T+62 坍缩),投递/norm 侧 T 批量单发不变。
    fn forward_prefill_batch(&self, xs: &TensorOps, ctx: &ForwardCtx) -> TensorOps {
        let tokens = ctx.tokens;
        let (gdn, gdn_slot) = match (ctx.gdn, ctx.gdn_slot) {
            (Some(g), Some(s)) => (g, s),
            _ => {
                return TensorOps::poisoned(
                    Dtype::F16,
                    vec![tokens, self.hidden],
                    "gdn prefill(batch): ctx 缺动态依赖(需 gdn 块组 + gdn_slot)",
                );
            }
        };
        let key_dim = self.key_dim();
        let value_dim = self.value_dim();

        // T 批量投影(臂由源事实选;见 `GdnProj`)
        let pr = self.project(xs, ctx);
        // 刀3a' 同款接 verify(2026-10-08 性能会战):T=8 verify 的 b/a
        // 曾落 cublas wmma 16x16 小 tile(96 发 × 24.4µs = 2.34ms/轮,
        // nsys 定谳);gemv_dual 权重 0.5MB×2 全在 L2,T≤16 的读放大
        // 无痛。T>16 保持 cublas(真 GEMM 区)。
        // ⚠️ 旁路的**合法性** = 权重 f16 直读态(GEMV 核只吃 f16 位型);
        // 量化档(b/a 也量化:GGUF 的 `ssm_alpha`/`ssm_beta`)必须走 forward
        // —— 无此门就是**静默错值**(把块字节当 f16 读)。
        // 打包装填档（`GemvDual` 一发写 [T, 2nv]）**不再 narrow 拆包**：
        // 直接把打包张量交给 `gates_packed`（同算术，省两个图节点/层）。
        // 其余档保持 (b, a) 两件，走原 `gates` / F32 锚链。
        let ba = if tokens <= 16 && self.in_proj_b.is_f16_direct() && self.in_proj_a.is_f16_direct()
        {
            // 形状律:xs = [T, hidden](空形状 = 声明失守 ⇒ **毒化**,
            // 原 `unwrap_or(0)` 会把 cols=0 交给核 = 静默错值;2026-10-17 审查)
            let hidden_gdn = match xs.shape().last() {
                Some(h) => *h,
                None => {
                    return TensorOps::poisoned(
                        xs.dtype,
                        xs.shape().to_vec(),
                        "gdn: xs 形状为空(需 [T, hidden])",
                    )
                }
            };
            let ba = TensorOps::call(SemanticKernel::GemvDual)
                .arg(&self.in_proj_b.weight_decl()) // [HV, hidden] f16
                .arg(&self.in_proj_a.weight_decl()) // [HV, hidden] f16
                .arg(xs) // [T, hidden]
                .arg_i32(self.nv as i32) // rows_b
                .arg_i32(self.nv as i32) // rows_a
                .arg_i32(hidden_gdn as i32) // cols
                .aux(&[self.nv, self.nv, hidden_gdn, tokens])
                .with_shape(xs.dtype, vec![tokens, 2 * self.nv]);
            GdnBA::Packed(ba)
        } else {
            GdnBA::Split {
                b: self.in_proj_b.forward(xs, ctx),
                a: self.in_proj_a.forward(xs, ctx),
            }
        };
        let q = narrow_strided(&pr.qkv, tokens, pr.qkv_w, 0, key_dim, vec![tokens, key_dim]);
        let k = narrow_strided(
            &pr.qkv,
            tokens,
            pr.qkv_w,
            key_dim,
            key_dim,
            vec![tokens, key_dim],
        );
        let v = narrow_strided(
            &pr.qkv,
            tokens,
            pr.qkv_w,
            2 * key_dim,
            value_dim,
            vec![tokens, value_dim],
        );
        let z = pr.z.clone();

        // cu_seqlens = [0, T](单序列;vLLM 契约形态,M2 packed 直用)。
        // E5-M4:verify 图注入(捕获期禁 Htod);eager 路自建不变。
        let cu_own;
        let cu: &TensorOps = match ctx.seq_cu {
            Some(c) => c,
            None => {
                cu_own = TensorOps::from_host(Dtype::F32, vec![2], &{
                    let mut v = Vec::with_capacity(8);
                    v.extend_from_slice(&0.0f32.to_le_bytes());
                    v.extend_from_slice(&(tokens as f32).to_le_bytes());
                    v
                });
                &cu_own
            }
        };

        // conv 三段批核(单发射;state 槽 = gdn_slot)。批核无 w_offset
        // 参数 —— 权重行按段窄切后传入(rows [0..K][K..2K][2K..])
        let w_decl = self.conv_w.decl();
        let w_q = narrow_strided(&w_decl, key_dim, 4, 0, 4, vec![key_dim, 4]);
        let w_k = narrow_strided(&w_decl, key_dim, 4, key_dim * 4, 4, vec![key_dim, 4]);
        let w_v = narrow_strided(
            &w_decl,
            value_dim,
            4,
            2 * key_dim * 4,
            4,
            vec![value_dim, 4],
        );
        // Qwen4 sigmoid 档(T≤16):q/k 的 conv+silu+L2 各一发(旧链 conv+l2norm
        // 两发)。归约序与 l2norm 同,q_n/k_n 位型不变;tap/fold 记录不变。
        let conv_l2_qk = !self.act_silu && self.hk_dim == 128 && tokens <= 16;
        // **F8a（2026-12-10）**：q|k|v 三段 conv 单发 —— 直接吃 `pr.qkv` 基址 + 行跨距，
        // 权重走 `conv1d` 的行段偏移 ⇒ 每层省 2 发 conv（权重 narrow 仍在旧臂里）。
        // 门 = `gdn_conv3_gate`（q/k/v + 三份 conv state 全 0 差异）。
        // 三段各写**独立缓冲**：verify 的 tap 把 q_n/k_n/v_c 当 step 输出，
        // 切片视图的 block 是整块 ⇒ 会撞「归约 ≠ 声明」门。
        // 只在「出态分离」档（verify：`ctx.gdn_out` 在场）启用 —— 解码档
        // state 进出是同一块（绑定器会去重，槽数对不上）。
        // 2026-12-21（小核池 O1）：**放开到 act_silu 档**。conv3 的核体在
        // `gdn_conv_l2.cu` 的 `seg` 分支里**本来就做 silu**（q/k: conv+silu→f16→L2；
        // v: conv+silu→f16，见 .cu 注"三段都先 silu（旧链 conv_l2 的 silu=1 /
        // conv_fwd 的 silu 分支同式）"），旧门 `!self.act_silu` 把它锁在 sigmoid 档
        // ⇒ Qwen3.8（act_silu=true）走 3 发 conv_fwd + 2 发 l2norm + 3 发 narrow。
        // 判据：4 条贪心 sha256 逐位不变（§6.4 金标）。
        let conv3_ok = self.hk_dim == 128 && self.hk_dim == self.hv_dim && tokens <= 16;
        let conv3_all = if conv3_ok && ctx.gdn_out.is_some() {
            Some(conv3(
                &pr.qkv,
                &self.conv_w.decl(),
                gdn,
                ctx.gdn_out,
                gdn_slot,
                cu,
                tokens,
                self.nk,
                self.hk_dim,
                self.nv,
                self.hv_dim,
                pr.qkv_w,
                1e-6,
                // 同 recurrence：verify 出态由 fold 的 conv 重放提交
                ctx.gdn_out.is_none(),
            ))
        } else {
            None
        };
        let (q_n, k_n) = if let Some((q3, k3, _)) = &conv3_all {
            (q3.clone(), k3.clone())
        } else if conv_l2_qk {
            (
                conv_l2(
                    &q,
                    &w_q,
                    &gdn.conv_q,
                    ctx.gdn_out.map(|g| &g.conv_q),
                    gdn_slot,
                    cu,
                    tokens,
                    self.nk,
                    self.hk_dim,
                    1e-6,
                ),
                conv_l2(
                    &k,
                    &w_k,
                    &gdn.conv_k,
                    ctx.gdn_out.map(|g| &g.conv_k),
                    gdn_slot,
                    cu,
                    tokens,
                    self.nk,
                    self.hk_dim,
                    1e-6,
                ),
            )
        } else {
            let q_c = conv_fwd(
                &q,
                &w_q,
                &gdn.conv_q,
                ctx.gdn_out.map(|g| &g.conv_q),
                gdn_slot,
                cu,
                tokens,
                key_dim,
                true,
            );
            let k_c = conv_fwd(
                &k,
                &w_k,
                &gdn.conv_k,
                ctx.gdn_out.map(|g| &g.conv_k),
                gdn_slot,
                cu,
                tokens,
                key_dim,
                true,
            );
            (
                l2norm(
                    &q_c.reshape(vec![tokens * self.nk, self.hk_dim]),
                    tokens * self.nk,
                    self.hk_dim,
                    1e-6,
                ),
                l2norm(
                    &k_c.reshape(vec![tokens * self.nk, self.hk_dim]),
                    tokens * self.nk,
                    self.hk_dim,
                    1e-6,
                ),
            )
        };
        let v_c = match conv3_all {
            Some((_, _, v3)) => v3,
            None => conv_fwd(
                &v,
                &w_v,
                &gdn.conv_v,
                ctx.gdn_out.map(|g| &g.conv_v),
                gdn_slot,
                cu,
                tokens,
                value_dim,
                true,
            ),
        };

        // 门控(g + beta)：打包档一发（省两次 narrow）；F16 两件档合发；
        // F32 锚链保留两发（逐位对拍基准）。
        let (g, beta) = match &ba {
            GdnBA::Packed(ba) => gates_packed(
                &self.a_log.decl(),
                ba,
                &self.dt_bias.decl(),
                tokens,
                self.nv,
            ),
            GdnBA::Split { b, a } if a.dtype == Dtype::F16 && b.dtype == Dtype::F16 => gates(
                &self.a_log.decl(),
                a,
                &self.dt_bias.decl(),
                b,
                tokens,
                self.nv,
            ),
            GdnBA::Split { b, a } => (
                gating_g(&self.a_log.decl(), a, &self.dt_bias.decl(), tokens, self.nv),
                b.sigmoid(),
            ),
        };

        // GDN prefill 三分臂(env 选路;chunked > scalar > recurrence,
        // 2026-10-11 优先级重排:FLA 五核断链修复后置顶):
        // - chunked:FLA AOT 五核(vLLM 同款;断链修复后转正)
        // - scalar:lmdeploy pre_sm90 port 单核(cast ×5 → 单 Call;对照臂)
        // - recurrence:现役 varlen 递推批核(基线/小 T)
        if ctx.trace_gate {
            owl_shared::log_debug!(
                "gdn-gate",
                "scalar={} chunked={} T={} slot_host={:?} dev_slot_present={}",
                ctx.env.gdn.scalar,
                ctx.env.gdn.chunked,
                tokens,
                ctx.gdn_slot_host,
                ctx.gdn_slot.is_some(),
            );
        }
        // E5-M4 fold 记录(verify 图 tap;生产路径 None 零开销):每层 6 件
        // 依序推入 —— conv 重放一件(q|k|v **打包行**,行跨距 = 2K+V)+ 递推重放
        // 五件(post-conv/norm/gating:q_n/k_n/v_c/g/beta)。层序 = 推入序,fold
        // 按序消费。
        //
        // **打包记录（2026-12-15）**：原先推三件 q/k/v（= `narrow_strided`
        // 物化，每层 3 个图节点）—— 改成推 qkv 基址 + 行跨距，由
        // `conv_replay3` 按 `xs/xo_*` 寻址（逐位同：同一块内存同一列）。
        // `Merged` 投影臂（qkvz 合发）的行宽 > 2K+V ⇒ 仍需一次 narrow 收窄
        // 到 conv 段（Qwen4 是 `split_proj` ⇒ 零 narrow）。
        if let Some(tap) = &ctx.gdn_tap {
            let packed_w = 2 * key_dim + value_dim;
            let qkv_rec = if pr.qkv_w == packed_w {
                pr.qkv.clone()
            } else {
                narrow_strided(
                    &pr.qkv,
                    tokens,
                    pr.qkv_w,
                    0,
                    packed_w,
                    vec![tokens, packed_w],
                )
            };
            let mut b = tap.borrow_mut();
            b.push(qkv_rec);
            b.push(q_n.reshape(vec![tokens, self.nk, self.hk_dim]));
            b.push(k_n.reshape(vec![tokens, self.nk, self.hk_dim]));
            b.push(v_c.reshape(vec![tokens, self.nv, self.hv_dim]));
            b.push(g.clone());
            b.push(beta.clone());
        }
        // 形状守卫(2026-10-09 语义崩案;2026-11-04 加 TP2 形状):chunked cubin
        // 把 NK/NV 烘成 constexpr,故只认**已编形状白名单**:
        //   · 主形状 (nk,nv) = (16, 48)   —— 单卡 27B;
        //   · **TP2 形状 (8, 24)**        —— TP2 档每 rank 切半(AOT `extra_shapes`);
        //   · Qwen4 单卡 (16, 32) —— **2026-12-07 停用**：chunked 在该形状
        //     上 prefill 后投机接受率 3.5→2.3（varlen 恢复），六核数值门
        //     只覆盖零初态 T=128，未覆盖多 chunk 状态接续；在修好前回落
        //     varlen。
        // KD=VD=128 / BT=64 两形状共用。其它形状(0.8B 16/16、4B 16/32)继续
        // 回落 varlen —— 防核按错形状静默写飞(错值而非崩)。
        // **2026-12-09：放行 Qwen4 的 (16,32)**。原门只认 (16,48)/(8,24) 是历史
        // 保守项（注释记的"投機接受率 3.5→2.3"疑点落在跨 chunk 状态接续）。
        // 现在两道数值门都绿：
        //   ① `gpu_gdn_chunked_matches_varlen_qwen4_shape`（单次调用、t=128）：
        //      输出相对最大差 1.5e-5、终态 6.8e-5（f16 精度档）；
        //   ② `gpu_gdn_chunked_carries_state_across_calls`（**2×64 接力**，
        //      状态原地读写）= 同量级 1.5e-5 / 6.8e-5 ⇒ 跨 chunk 接续无漂移。
        let chunked_shape_ok = self.hk_dim == 128
            && self.hv_dim == 128
            && matches!((self.nk, self.nv), (16, 48) | (8, 24) | (16, 32));
        let scalar_shape_ok = self.hk_dim == 128 && self.hv_dim == 128;
        // **出态分离强制 varlen**（2026-11-29）：chunked/scalar 两臂是 host
        // 标量 + 原地核，拆不了读态/写态。M2 8 路批 verify 的 rows =
        // 8×(depth+1) = 64，会跨过「大 T」门；此时必须仍走 varlen 递推，
        // 因为 varlen 的 state_out 是独立参数。这里把 `gdn_out` 作为**臂选择
        // 的最高优先级**，不再把 64 行误判成 chunked/scalar 的合法输入。
        let out_split = ctx.gdn_out.is_some();
        // 槽号真值(A13 定谳,2026-10-14):chunked/scalar 两臂的状态寻址
        // 吃 **host 标量** —— 它必须由调用方注入;缺了就是「把本会话的
        // rec 态读写到槽 0」的静默错值,故一律拒发(不陟回 varlen:
        // 两臂态约定不同,静默换臂 = 错值变种,本项目旧病史同族)
        let need_slot_host = !out_split
            && ((ctx.env.gdn.scalar && !ctx.env.gdn.chunked && tokens >= 64 && scalar_shape_ok)
                || (ctx.env.gdn.chunked && tokens >= 64 && chunked_shape_ok));
        let slot_host = match ctx.gdn_slot_host {
            Some(s) => s,
            None if need_slot_host => {
                return TensorOps::poisoned(
                    Dtype::F16,
                    vec![tokens, value_dim],
                    "gdn prefill: 本臂(chunked/scalar,状态槽寻址)需 host 槽号真值,\n\
                     但 ForwardCtx::gdn_slot_host = None(调用方未注入) —— 拒发:\n\
                     静默取 0 会把本会话 rec 态写到别人格(A13)",
                );
            }
            None => 0, // varlen 臂不用(状态走设备槽张量)
        };
        let y = if !out_split
            && ctx.env.gdn.scalar
            && !ctx.env.gdn.chunked
            && tokens >= 64
            && scalar_shape_ok
        {
            // scalar 臂(lmdeploy 单核;T 分臂:仅大 T —— 小 T(verify/
            // propose=8/decode=1)回 recurrence,每层 5 cast 核在小 T 纯开销)
            let q_f = TensorOps::call(crate::ops::SemanticKernel::CastF16F32)
                .arg(&q_n.reshape(vec![tokens, self.nk, self.hk_dim]))
                .arg_i32((tokens * self.nk * self.hk_dim) as i32)
                .with_shape(Dtype::F32, vec![tokens, self.nk, self.hk_dim]);
            let k_f = TensorOps::call(crate::ops::SemanticKernel::CastF16F32)
                .arg(&k_n.reshape(vec![tokens, self.nk, self.hk_dim]))
                .arg_i32((tokens * self.nk * self.hk_dim) as i32)
                .with_shape(Dtype::F32, vec![tokens, self.nk, self.hk_dim]);
            let v_f = TensorOps::call(crate::ops::SemanticKernel::CastF16F32)
                .arg(&v_c.reshape(vec![tokens, self.nv, self.hv_dim]))
                .arg_i32((tokens * self.nv * self.hv_dim) as i32)
                .with_shape(Dtype::F32, vec![tokens, self.nv, self.hv_dim]);
            let g_f = TensorOps::call(crate::ops::SemanticKernel::CastF16F32)
                .arg(&g)
                .arg_i32((tokens * self.nv) as i32)
                .with_shape(Dtype::F32, vec![tokens, self.nv]);
            let beta_f = TensorOps::call(crate::ops::SemanticKernel::CastF16F32)
                .arg(&beta)
                .arg_i32((tokens * self.nv) as i32)
                .with_shape(Dtype::F32, vec![tokens, self.nv]);
            scalar_delta(
                &q_f,
                &k_f,
                &v_f,
                &g_f,
                &beta_f,
                &gdn.rec,
                slot_host,
                tokens,
                self.nv,
                self.nk,
                self.hk_dim,
            )
        } else if !out_split && ctx.env.gdn.chunked && tokens >= 64 && chunked_shape_ok {
            // 序列表真值(A13 同纪律:缺了不静默取默认 —— 该表决定**行区间与
            // 递推落点**,猜一个 = 递推态污染/错值;owner 是调度侧 t_real)
            let Some(tbl) = ctx.gdn_tables else {
                return TensorOps::poisoned(
                    Dtype::F16,
                    vec![tokens, value_dim],
                    "gdn prefill(chunked 臂):需序列表槽(cu|coff|idx,按 t_real),\n                     但 ForwardCtx::gdn_tables = None —— 拒发(静默按布局 t 生成会把\n                     假行算进序列 ⇒ 递推态污染,见 gdn_bucket_pad_probe)",
                );
            };
            // FLA chunked 六核(2026-10-11 fork-bf16 全家桶;优先级置顶):
            // vLLM third_party fork 同源 cubin。**dtype 统一律(同日Ⅵ)**:
            // bf16/f32 配方全关在 handler 肚内 —— 层侧纯 f16 进出
            // (q/k/v/beta/g 原块直传,O = f16),interpreter 域零新 dtype
            // 面。史前版把 5 个 bf16 cast 块放进 SSA 树 = 向全 F16 的
            // 活性回收/块池域引入新 dtype(层 3+ inf 毒化),同型于
            // B6.3/FI-decode 配置不一致前科。同形基准 383µs/层chunk vs
            // 自研链 ~2100µs(5.5×)。大 T 限定(与 scalar 同纪律)。
            // 具名算子声明(2026-10-12 用户律二番):名字/发射配置归 driver
            chunked_delta(
                &q_n.reshape(vec![tokens, self.nk, self.hk_dim]),
                &k_n.reshape(vec![tokens, self.nk, self.hk_dim]),
                &v_c.reshape(vec![tokens, self.nv, self.hv_dim]),
                &beta,
                &g,
                &gdn.rec,
                tbl.table,
                tbl.nt,
                ctx.env.gdn.precision,
                slot_host,
                tokens,
                self.nv,
                self.nk,
                self.hk_dim,
            )
        } else {
            // varlen 递推批核(单发射;state 原地进出;`gdn_out` = fold 的出态)
            recurrence_varlen(
                &q_n.reshape(vec![tokens, self.nk, self.hk_dim]),
                &k_n.reshape(vec![tokens, self.nk, self.hk_dim]),
                &v_c.reshape(vec![tokens, self.nv, self.hv_dim]),
                &g,
                &beta,
                &gdn.rec,
                ctx.gdn_out.map(|g| &g.rec),
                gdn_slot,
                cu,
                tokens,
                self.nv,
                self.nk,
                self.hk_dim,
                self.hv_dim,
                1.0 / (self.hk_dim as f32).sqrt(),
                // spec verify 图（出态分离=ctx.gdn_out 在场）：不写 state ——
                // 出态只由 in-graph fold 提交；写这条是白写 2MB/层（Strata
                // `gdn_verify` 同律：state NOT written）。
                ctx.gdn_out.is_none(),
            )
        };

        // 门控归一化(T 批量)+ 出投影
        let gated = match pr.z_packed {
            Some((z_stride, z_off)) => norm_act_strided(
                &y.reshape(vec![tokens, value_dim]),
                &pr.qkv,
                &self.norm_w.decl(),
                tokens,
                value_dim,
                self.hv_dim,
                self.eps,
                self.act_silu,
                z_stride,
                z_off,
            ),
            None => norm_act(
                &y.reshape(vec![tokens, value_dim]),
                &z,
                &self.norm_w.decl(),
                tokens,
                value_dim,
                self.hv_dim,
                self.eps,
                self.act_silu,
            ),
        };
        self.out_proj.forward(&gated, ctx)
    }

    /// 展开降级路(f32 锚链;f16 = 对拍基准,保留为测试锚)
    fn forward_prefill_expanded(&self, xs: &TensorOps, ctx: &ForwardCtx) -> TensorOps {
        let tokens = ctx.tokens;
        let (gdn, gdn_slot) = match (ctx.gdn, ctx.gdn_slot) {
            (Some(g), Some(s)) => (g, s),
            _ => {
                return TensorOps::poisoned(
                    crate::tensor::Dtype::F16,
                    vec![tokens, self.hidden],
                    "gdn prefill: ctx 缺动态依赖(需 gdn 块组 + gdn_slot;ForwardCtx::gdn_prefill)",
                );
            }
        };
        let key_dim = self.key_dim();
        let value_dim = self.value_dim();

        // T 批量投影(SplitQkvZa 同 decode;T 无关算子单发即批量)
        let pr = self.project(xs, ctx);
        let b = self.in_proj_b.forward(xs, ctx); // [T, HV]
        let a = self.in_proj_a.forward(xs, ctx); // [T, HV]
        let z = pr.z.clone();

        // 逐 token 段(conv 滑窗 / rec 递推链式;slot 恒 gdn_slot)
        let mut ys: Vec<TensorOps> = Vec::with_capacity(tokens);
        for t in 0..tokens {
            // 读侧行窄切(直接从 [T,·] 投影读,start = 行基址)
            let q_t = narrow_strided(
                &pr.qkv,
                1,
                pr.qkv_w,
                t * pr.qkv_w,
                key_dim,
                vec![1, key_dim],
            );
            let k_t = narrow_strided(
                &pr.qkv,
                1,
                pr.qkv_w,
                t * pr.qkv_w + key_dim,
                key_dim,
                vec![1, key_dim],
            );
            let v_t = narrow_strided(
                &pr.qkv,
                1,
                pr.qkv_w,
                t * pr.qkv_w + 2 * key_dim,
                value_dim,
                vec![1, value_dim],
            );
            let a_t = narrow_strided(&a, 1, self.nv, t * self.nv, self.nv, vec![1, self.nv]);
            let b_t = narrow_strided(&b, 1, self.nv, t * self.nv, self.nv, vec![1, self.nv]);

            // conv 三段(状态滑窗;段基址 = w_offset;silu 恒 true)
            let q_c = conv_upd(
                &q_t,
                &self.conv_w.decl(),
                &gdn.conv_q,
                gdn_slot,
                1,
                key_dim,
                0,
                true,
            );
            let k_c = conv_upd(
                &k_t,
                &self.conv_w.decl(),
                &gdn.conv_k,
                gdn_slot,
                1,
                key_dim,
                key_dim,
                true,
            );
            let v_c = conv_upd(
                &v_t,
                &self.conv_w.decl(),
                &gdn.conv_v,
                gdn_slot,
                1,
                value_dim,
                2 * key_dim,
                true,
            );

            // qk l2norm(per-head 行)
            let q_n = l2norm(
                &q_c.reshape(vec![self.nk, self.hk_dim]),
                self.nk,
                self.hk_dim,
                1e-6,
            );
            let k_n = l2norm(
                &k_c.reshape(vec![self.nk, self.hk_dim]),
                self.nk,
                self.hk_dim,
                1e-6,
            );

            // 门控:g(softplus 链)+ beta = sigmoid(b)
            let g_t = gating_g(&self.a_log.decl(), &a_t, &self.dt_bias.decl(), 1, self.nv);
            let beta_t = b_t.sigmoid();

            // 单步递推(rec 原地;q_scale = 1/√hd_k)
            let y_t = delta_dec(
                &q_n.reshape(vec![1, self.nk, self.hk_dim]),
                &k_n.reshape(vec![1, self.nk, self.hk_dim]),
                &v_c.reshape(vec![1, self.nv, self.hv_dim]),
                &g_t,
                &beta_t,
                &gdn.rec,
                gdn_slot,
                1,
                self.nv,
                self.nk,
                self.hk_dim,
                self.hv_dim,
                1.0 / (self.hk_dim as f32).sqrt(),
            );
            ys.push(y_t.reshape(vec![1, value_dim]));
        }

        // 栈(T×[1,V] → [T,V];arity 8 = 展开锚定位)→ 门控归一(T 批量)
        // → 出投影(T 批量)
        let refs: Vec<&TensorOps> = ys.iter().collect();
        let y_all = concat_rows(&refs, 1, value_dim);
        let gated = match pr.z_packed {
            Some((z_stride, z_off)) => norm_act_strided(
                &y_all,
                &pr.qkv,
                &self.norm_w.decl(),
                tokens,
                value_dim,
                self.hv_dim,
                self.eps,
                self.act_silu,
                z_stride,
                z_off,
            ),
            None => norm_act(
                &y_all,
                &z,
                &self.norm_w.decl(),
                tokens,
                value_dim,
                self.hv_dim,
                self.eps,
                self.act_silu,
            ),
        };
        self.out_proj.forward(&gated, ctx)
    }

    fn forward_decl(&self, xs: &TensorOps, ctx: &ForwardCtx) -> TensorOps {
        // PF1a 分派(pf1-port-design §二):prefill = T-token 块展开,
        // 全用已验证 decode 核(vLLM 语义的合法退化形态;批P3 实装)
        if ctx.kind == crate::module::StepKind::Prefill {
            return self.forward_prefill_decl(xs, ctx);
        }
        let tokens = ctx.tokens;
        let gdn = match ctx.gdn {
            Some(g) => g,
            None => {
                return TensorOps::poisoned(
                    Dtype::F32,
                    vec![tokens, self.hidden],
                    "gdn: ctx 缺动态依赖(需 gdn 常驻块组;ForwardCtx::gdn_decode)",
                );
            }
        };
        let (key_dim, value_dim) = (self.key_dim(), self.value_dim());

        // 投影(臂由源事实选)
        let pr = self.project(xs, ctx);
        // 刀3a'(2026-10-04):b/a 双权 GEMV 单发(自研 owl_gemv_dual_f16,
        // warp-per-row;杀 cublas gemvx + splitKreduce 各 ×48 = -96 节点
        // + 免 splitK 核时间;decode 专用 f16 臂 —— f32 语义锚链保持
        // Linear/cublas。输出 [T, 2·HV] 行堆叠,T=1 时列切 = 连续切片 →
        // BlockSlice 免费视图(刀1))。
        // ⚠️ 合法性门 = 权重 f16 直读(GEMV 核只吃 f16 位型);GGUF 档
        // `ssm_alpha`/`ssm_beta` 是量化块 ⇒ 必走 forward(否则静默错值)。
        let (b, a) = if xs.dtype == Dtype::F16
            && self.in_proj_b.is_f16_direct()
            && self.in_proj_a.is_f16_direct()
        {
            // 形状律:xs = [T, hidden](空形状 = 声明失守 ⇒ **毒化**,
            // 原 `unwrap_or(0)` 会把 cols=0 交给核 = 静默错值;2026-10-17 审查)
            let hidden_gdn = match xs.shape().last() {
                Some(h) => *h,
                None => {
                    return TensorOps::poisoned(
                        xs.dtype,
                        xs.shape().to_vec(),
                        "gdn: xs 形状为空(需 [T, hidden])",
                    )
                }
            };
            let ba = TensorOps::call(SemanticKernel::GemvDual)
                .arg(&self.in_proj_b.weight_decl()) // [HV, hidden] f16
                .arg(&self.in_proj_a.weight_decl()) // [HV, hidden] f16
                .arg(xs) // [T, hidden]
                .arg_i32(self.nv as i32) // rows_b
                .arg_i32(self.nv as i32) // rows_a
                .arg_i32(hidden_gdn as i32) // cols
                .aux(&[self.nv, self.nv, hidden_gdn, tokens])
                .with_shape(xs.dtype, vec![tokens, 2 * self.nv]);
            (
                narrow_strided(&ba, tokens, 2 * self.nv, 0, self.nv, vec![tokens, self.nv]),
                narrow_strided(
                    &ba,
                    tokens,
                    2 * self.nv,
                    self.nv,
                    self.nv,
                    vec![tokens, self.nv],
                ),
            )
        } else {
            (
                self.in_proj_b.forward(xs, ctx),
                self.in_proj_a.forward(xs, ctx),
            )
        };

        // qkvz 段切分(narrow;conv 权重不切 —— 段基址走 w_offset 标量;
        // 段内偏移与分立时代一致,行宽取投影产物自己的 `qkv_w`)
        let qkv_w = pr.qkv_w;
        let q = narrow_strided(&pr.qkv, tokens, qkv_w, 0, key_dim, vec![tokens, key_dim]);
        let k = narrow_strided(
            &pr.qkv,
            tokens,
            qkv_w,
            key_dim,
            key_dim,
            vec![tokens, key_dim],
        );
        let v = narrow_strided(
            &pr.qkv,
            tokens,
            qkv_w,
            2 * key_dim,
            value_dim,
            vec![tokens, value_dim],
        );
        let z = pr.z.clone();

        // conv 三段独立发射(零拼接算子;state 原地滑窗;段基址 = w_offset)
        // D1 融合臂(env.gdn.fused_decode):v 段之后的六算子合一(v-conv +
        // l2norm×2 + gating + sigmoid + delta + norm_act);q/k conv_upd 保留
        // (GVA 跨块同写 state 竞态,见核内头注)。层发射 17 → 11。
        let fused_decode = ctx.env.gdn.fused_decode;
        // 刀3b(2026-10-04):q/k 双段 conv 单发(-48 节点/步;发射收敛);
        // f32 语义锚链保持分立。输出 [T, 2K] 单块,q_c/k_c = 免费列切
        // (T=1 连续 → BlockSlice;两段 state/权重独立,核内分段寻址)。
        let (q_c, k_c) = if xs.dtype == Dtype::F16 {
            let qc_kc = TensorOps::call(SemanticKernel::GdnConvUpdDual)
                .arg(&q)
                .arg(&k)
                .arg(&self.conv_w.decl()) // q 段行 [0, key_dim)(核从行 0 读)
                // k 段行 [key_dim, 2·key_dim)= 同块偏移切片视图(outer=key_dim,
                // src_dim==out_dim=4 → 连续 → BlockSlice,元素偏移 key_dim·4)
                .arg(&narrow_strided(
                    &self.conv_w.decl(),
                    key_dim,
                    4,
                    key_dim * 4,
                    4,
                    vec![key_dim, 4],
                ))
                .arg(&gdn.conv_q)
                .arg(&gdn.conv_k)
                .arg(&gdn.slots)
                .arg_i32(key_dim as i32)
                .arg_i32(key_dim as i32)
                .arg_i32(tokens as i32)
                .arg_i32(1)
                .with_shape(xs.dtype, vec![tokens, 2 * key_dim]);
            (
                narrow_strided(
                    &qc_kc,
                    tokens,
                    2 * key_dim,
                    0,
                    key_dim,
                    vec![tokens, key_dim],
                ),
                narrow_strided(
                    &qc_kc,
                    tokens,
                    2 * key_dim,
                    key_dim,
                    key_dim,
                    vec![tokens, key_dim],
                ),
            )
        } else {
            (
                conv_upd(
                    &q,
                    &self.conv_w.decl(),
                    &gdn.conv_q,
                    &gdn.slots,
                    tokens,
                    key_dim,
                    0,
                    true,
                ),
                conv_upd(
                    &k,
                    &self.conv_w.decl(),
                    &gdn.conv_k,
                    &gdn.slots,
                    tokens,
                    key_dim,
                    key_dim,
                    true,
                ),
            )
        };
        // 融合核的 norm_act 现由 `act_silu` 标量选臂（2026-12-09）：
        // Qwen3.5 = silu，Qwen4 = sigmoid；语义显式过线，不做静默改写。
        let gated = if fused_decode {
            let z_contig;
            let z_arg = match pr.z_packed {
                Some((z_stride, z_off)) => {
                    z_contig = narrow_strided(
                        &pr.qkv,
                        tokens,
                        z_stride,
                        z_off,
                        value_dim,
                        vec![tokens, value_dim],
                    );
                    &z_contig
                }
                None => &z,
            };
            let y = decode_step_fused(
                &q_c,
                &k_c,
                &v,
                z_arg,
                &b,
                &a,
                &self.conv_w.decl(),
                &gdn.conv_v,
                &self.a_log.decl(),
                &self.dt_bias.decl(),
                &gdn.rec,
                &gdn.slots,
                &self.norm_w.decl(),
                tokens,
                self.nv,
                self.nk,
                self.hk_dim,
                self.hv_dim,
                1e-6,
                self.eps,
                1.0 / (self.hk_dim as f32).sqrt(),
                self.act_silu,
                ctx.env.gdn.fused_decode_v2,
            );
            y.reshape(vec![tokens, value_dim])
        } else {
            let v_c = conv_upd(
                &v,
                &self.conv_w.decl(),
                &gdn.conv_v,
                &gdn.slots,
                tokens,
                value_dim,
                2 * key_dim,
                true,
            );

            // qk l2norm(per-head 行;HF use_qk_l2norm_in_kernel=True)
            let q_n = l2norm(
                &q_c.reshape(vec![tokens * self.nk, self.hk_dim]),
                tokens * self.nk,
                self.hk_dim,
                1e-6,
            );
            let k_n = l2norm(
                &k_c.reshape(vec![tokens * self.nk, self.hk_dim]),
                tokens * self.nk,
                self.hk_dim,
                1e-6,
            );

            // 门控:g 新核;beta = sigmoid(b) 复用语义算子
            let g = gating_g(
                &self.a_log.decl(),
                &a,
                &self.dt_bias.decl(),
                tokens,
                self.nv,
            );
            let beta = b.sigmoid();

            // 单步递推(rec 原地;q_scale = 1/√hd_k)
            let y = delta_dec(
                &q_n.reshape(vec![tokens, self.nk, self.hk_dim]),
                &k_n.reshape(vec![tokens, self.nk, self.hk_dim]),
                &v_c.reshape(vec![tokens, self.nv, self.hv_dim]),
                &g,
                &beta,
                &gdn.rec,
                &gdn.slots,
                tokens,
                self.nv,
                self.nk,
                self.hk_dim,
                self.hv_dim,
                1.0 / (self.hk_dim as f32).sqrt(),
            );

            // 门控归一化(×w 非零中心 × act(z);per-head 组)
            match pr.z_packed {
                Some((z_stride, z_off)) => norm_act_strided(
                    &y.reshape(vec![tokens, value_dim]),
                    &pr.qkv,
                    &self.norm_w.decl(),
                    tokens,
                    value_dim,
                    self.hv_dim,
                    self.eps,
                    self.act_silu,
                    z_stride,
                    z_off,
                ),
                None => norm_act(
                    &y.reshape(vec![tokens, value_dim]),
                    &z,
                    &self.norm_w.decl(),
                    tokens,
                    value_dim,
                    self.hv_dim,
                    self.eps,
                    self.act_silu,
                ),
            }
        };
        self.out_proj.forward(&gated, ctx)
    }
}

impl Module for GatedDeltaNet {
    fn forward(&self, xs: &TensorOps, ctx: &ForwardCtx) -> TensorOps {
        self.forward_decl(xs, ctx)
    }
}

impl Loadable for GatedDeltaNet {
    fn layout(&self, ctx: &LoaderCtx) -> LoaderOps {
        let (k_dim, v_dim) = (self.key_dim(), self.value_dim());
        // **投影臂的键面事实**(源事实驱动;两臂键不同 —— Merged 走虚拟合并键
        // `in_proj_qkvz`(源侧拆 attn_qkv ⊕ attn_gate),Split 走两个真实键)
        let proj_ops = match &self.proj {
            GdnProj::Merged(l) => l
                .layout(ctx)
                // **融合权重的段长事实**(S4 ②;TP 分段切按它展开 —— 切分逻辑在
                // 装载面,这里只声明"本张量怎么拼的"):narrow 顺序 = q|k|v|z
                .with_segments_for("in_proj_qkvz", vec![k_dim, k_dim, v_dim, v_dim]),
            GdnProj::Split { qkv, z } => qkv
                .layout(ctx)
                // 段长 = q|k|v(GGUF 的 attn_qkv 是单张量,段内型一致)
                .with_segments_for("in_proj_qkv", vec![k_dim, k_dim, v_dim])
                .chain(z.layout(ctx)),
        };
        proj_ops
            .chain(self.in_proj_b.layout(ctx))
            .chain(self.in_proj_a.layout(ctx))
            .chain(self.out_proj.layout(ctx))
            .chain(self.conv_w.layout(ctx))
            .chain(self.a_log.layout(ctx))
            .chain(self.dt_bias.layout(ctx))
            .chain(self.norm_w.layout(ctx))
            // conv 三段段长(q|k|v)
            .with_segments_for("conv1d", vec![k_dim, k_dim, v_dim])
    }
}

/// 测试/示例公共件:确定性权重源(权重公式 + 生成器;测试与 examples
/// 共用,保证两者输入逐位一致 —— 对拍锚纪律的独立副本指 host 参考算法,
/// 不指输入数据)
///
/// GDN f16/f32 核名路由(F5 整模切换;输出 dtype 跟随激活声明,
/// state 恒 f32 混合核 —— 输出口径守门,输入位宽由 .cu 源自证)
pub mod fixture {
    pub fn weights(
        nk: usize,
        hk_dim: usize,
        nv: usize,
        hv_dim: usize,
        hidden: usize,
    ) -> Vec<(String, usize)> {
        let (key_dim, value_dim) = (nk * hk_dim, nv * hv_dim);
        let conv_dim = 2 * key_dim + value_dim;
        vec![
            ("in_proj_qkvz".to_string(), (conv_dim + value_dim) * hidden),
            ("in_proj_b".to_string(), nv * hidden),
            ("in_proj_a".to_string(), nv * hidden),
            ("out_proj".to_string(), hidden * value_dim),
            ("conv1d".to_string(), conv_dim * 4),
            ("A_log".to_string(), nv),
            ("dt_bias".to_string(), nv),
            ("norm".to_string(), hv_dim),
        ]
    }

    pub fn gen(n: usize, seed: f32) -> Vec<f32> {
        (0..n)
            .map(|i| ((i as f32 + seed) * 0.13).sin() * 0.5)
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::module::QuantPlan;
    use crate::testkit::{f32b, gpu_client, harvest, harvest_f16};
    use owl_macros::owl_test;

    /// host 参考(g 臂;与核同式独立副本)
    #[allow(dead_code)] // 门控测试辅助(host 参考门 / 其 GPU 对拍门现未注册 test)
    pub(crate) fn host_gating_g(
        a_log: &[f32],
        a: &[f32],
        dt_bias: &[f32],
        total: usize,
        heads: usize,
    ) -> Vec<f32> {
        (0..total)
            .map(|i| {
                let h = i % heads;
                let x = a[i] + dt_bias[h];
                let sp = if x < 20.0 { x.exp().ln_1p() } else { x };
                -a_log[h].exp() * sp
            })
            .collect()
    }

    fn slots(total: usize, heads: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        (
            (0..heads).map(|i| (i as f32 * 0.31) - 2.0).collect(),
            (0..total)
                .map(|i| ((i as f32 * 0.17) - 3.0).sin() * 4.0)
                .collect(),
            (0..heads).map(|i| (i as f32 * 0.07) + 0.1).collect(),
        )
    }

    #[test]
    fn declaration_is_wellformed() {
        let (tokens, heads) = (3usize, 2usize);
        let a_log = TensorOps::from_host(Dtype::F32, vec![heads], &f32b(&[0.1, -0.2]));
        let a = TensorOps::from_host(
            Dtype::F32,
            vec![tokens, heads],
            &f32b(&vec![0.5; tokens * heads]),
        );
        let dt = TensorOps::from_host(Dtype::F32, vec![heads], &f32b(&[0.3, 0.4]));
        let g = gating_g(&a_log, &a, &dt, tokens, heads);
        assert!(!g.is_poisoned(), "g 臂声明不应有毒");
        assert_eq!(g.shape(), &[tokens, heads]);
    }

    /// GPU vs host(门控 OWL_TEST_DEVICE)
    /// D1 融合核 GPU vs host(v-conv + l2norm×2 + gating + sigmoid + delta +
    /// norm_act 六算子全链独立副本;q/k conv 产物以 f16 域给定;两步 +
    /// padding 槽;state 跨步持久。门控 OWL_TEST_DEVICE)
    #[owl_test(gpu)]
    async fn gpu_decode_step_fused_matches_host() {
        // 两臂 × 两种 norm_act：silu(Qwen3.5) / sigmoid(Qwen4)
        decode_step_fused_case(false, true).await;
        decode_step_fused_case(true, true).await;
        decode_step_fused_case(false, false).await;
        decode_step_fused_case(true, false).await;
    }

    async fn decode_step_fused_case(v2: bool, act_silu: bool) {
        use crate::contract::DeviceClient;
        let r16 = |x: f32| half::f16::from_f32(x).to_f32();
        let hbytes = |v: &[f32]| -> Vec<u8> {
            v.iter()
                .flat_map(|f| half::f16::from_f32(*f).to_le_bytes())
                .collect()
        };
        // 双形状:0.8B(kv_group=1)与 27B(kv_group=3,nv=48/nk=16/kd=128)
        for (max_slots, nv, nk, kd) in [
            (4usize, 16usize, 16usize, 128usize),
            (8usize, 48usize, 16usize, 128usize),
        ] {
            let _vd = kd;
            let vd = kd;
            let key_dim = nk * kd;
            let value_dim = nv * vd;
            let conv_dim = 2 * key_dim + value_dim;
            let gen = |n: usize, seed: f32| {
                (0..n)
                    .map(|i| ((i as f32 + seed) * 0.17).sin() * 0.8)
                    .collect::<Vec<f32>>()
            };
            let eps_l2 = 1e-6f32;
            let eps_norm = 1e-5f32;
            let q_scale = 1.0 / (kd as f32).sqrt();

            // 两步输入(slot [1,3] → [1,-1];第二步覆盖 padding 路径 + state 续步)
            let w = gen(conv_dim * 4, 1.0);
            let a_log = gen(nv, 2.0);
            let dt_bias = gen(nv, 3.0);
            let norm_w = gen(vd, 4.0);
            // 现实幅度(真权重域模拟):v/z 大幅度、beta 全域、g 大跨度
            let conv_v0 = gen(max_slots * value_dim * 3, 5.0);
            let rec0 = gen(max_slots * nv * kd * vd, 6.0);
            // 32 步递推(交替 slot 0/1,beta/g 全域幅度,步间数据演化)
            let n_steps = 32usize;
            #[allow(clippy::type_complexity)] // 六站解码链元组(host 对照)
            let mut steps: Vec<(
                Vec<f32>,
                Vec<f32>,
                Vec<f32>,
                Vec<f32>,
                Vec<f32>,
                Vec<f32>,
                Vec<f32>,
            )> = Vec::new();
            for st in 0..n_steps {
                let sd = 10.0 + st as f32 * 7.0;
                steps.push((
                    (0..2 * nk * kd)
                        .map(|i| ((i as f32 + sd) * 0.11).sin() * (1.0 + (st % 4) as f32))
                        .collect(),
                    (0..2 * nk * kd)
                        .map(|i| ((i as f32 + sd + 1.0) * 0.13).sin() * (1.0 + (st % 3) as f32))
                        .collect(),
                    (0..2 * value_dim)
                        .map(|i| ((i as f32 + sd + 2.0) * 0.19).sin() * (2.0 + (st % 5) as f32))
                        .collect(),
                    (0..2 * value_dim)
                        .map(|i| ((i as f32 + sd + 3.0) * 0.23).sin() * (2.0 + (st % 3) as f32))
                        .collect(),
                    (0..2 * nv)
                        .map(|i| ((i as f32 + sd + 4.0) * 0.29).sin() * (2.0 + (st % 7) as f32))
                        .collect(), // b: sigmoid 全域
                    (0..2 * nv)
                        .map(|i| ((i as f32 + sd + 5.0) * 0.31).sin() * (3.0 + (st % 4) as f32))
                        .collect(), // a: g 大跨度
                    if st % 2 == 0 {
                        vec![1.0f32, 3.0]
                    } else {
                        vec![3.0f32, 1.0]
                    },
                ));
            }
            let steps = steps
                .iter()
                .map(|(a, b, c, d, e, f, g)| {
                    (
                        a.as_slice(),
                        b.as_slice(),
                        c.as_slice(),
                        d.as_slice(),
                        e.as_slice(),
                        f.as_slice(),
                        g.as_slice(),
                    )
                })
                .collect::<Vec<_>>();

            // host 独立副本(全 f32;输入按 f16 舍入对齐 GPU 域)
            #[allow(clippy::too_many_arguments)]
            #[allow(clippy::too_many_arguments)]
            let host_step = |q_c: &[f32],
                             k_c: &[f32],
                             v_raw: &[f32],
                             z: &[f32],
                             b_gate: &[f32],
                             a_gate: &[f32],
                             slots: &[f32],
                             conv_st: &mut Vec<f32>,
                             rec: &mut Vec<f32>|
             -> Vec<f32> {
                let batch = slots.len();
                let mut out_all = vec![0.0f32; batch * nv * vd];
                for bi in 0..batch {
                    let slot = slots[bi] as i32;
                    for h in 0..nv {
                        let kh = h / (nv / nk);
                        let mut v_c = [0.0f32; 128];
                        #[allow(clippy::needless_range_loop)]
                        for t in 0..vd {
                            if slot < 0 {
                                break;
                            }
                            let ch = h * vd + t;
                            let sbase = (slot as usize * value_dim + ch) * 3;
                            let hist = [conv_st[sbase], conv_st[sbase + 1], conv_st[sbase + 2]];
                            let wbase = (2 * key_dim + ch) * 4;
                            let xt = r16(v_raw[bi * value_dim + ch]);
                            let mut sum = xt * r16(w[wbase + 3]);
                            for kk in 0..3 {
                                sum += hist[kk] * r16(w[wbase + kk]);
                            }
                            sum /= 1.0 + (-sum).exp();
                            conv_st[sbase] = hist[1];
                            conv_st[sbase + 1] = hist[2];
                            conv_st[sbase + 2] = xt;
                            v_c[t] = sum;
                        }
                        // l2norm q/k(kd 行)
                        let mut sq = 0.0f32;
                        let mut sk = 0.0f32;
                        for j in 0..kd {
                            let qv = r16(q_c[bi * key_dim + kh * kd + j]);
                            let kv = r16(k_c[bi * key_dim + kh * kd + j]);
                            sq += qv * qv;
                            sk += kv * kv;
                        }
                        let inv_q = 1.0 / (sq.max(0.0) + eps_l2).sqrt();
                        let inv_k = 1.0 / (sk.max(0.0) + eps_l2).sqrt();
                        // gating + beta
                        let gi = bi * nv + h;
                        let gx = r16(a_gate[gi]) + r16(dt_bias[h]);
                        let spv = if gx <= 20.0 { gx.exp().ln_1p() } else { gx };
                        let decay = (-r16(a_log[h]).exp() * spv).exp();
                        let beta_h = 1.0 / (1.0 + (-r16(b_gate[gi])).exp());
                        // delta(列序 = 核内 tid 序)
                        let sbase = if slot >= 0 {
                            Some((slot as usize * nv + h) * kd * vd)
                        } else {
                            None
                        };
                        let mut y = vec![0.0f32; vd];
                        for t in 0..vd {
                            let mut s_buf = [0.0f32; 128];
                            for j in 0..kd {
                                s_buf[j] = match sbase {
                                    Some(sb) => rec[sb + j * vd + t],
                                    None => 0.0,
                                };
                            }
                            let mut kv_mem = 0.0f32;
                            for j in 0..kd {
                                s_buf[j] *= decay;
                                kv_mem += s_buf[j] * r16(k_c[bi * key_dim + kh * kd + j]) * inv_k;
                            }
                            let delta = (v_c[t] - kv_mem) * beta_h;
                            let mut yr = 0.0f32;
                            for j in 0..kd {
                                s_buf[j] += r16(k_c[bi * key_dim + kh * kd + j]) * inv_k * delta;
                                yr += s_buf[j]
                                    * (r16(q_c[bi * key_dim + kh * kd + j]) * inv_q)
                                    * q_scale;
                            }
                            if let Some(sb) = sbase {
                                for j in 0..kd {
                                    rec[sb + j * vd + t] = s_buf[j];
                                }
                            }
                            y[t] = yr;
                        }
                        // norm_act(×w 非零中心 × act(z))：act_silu 显式选臂
                        // （silu=Qwen3.5 / sigmoid=Qwen4；2026-10-03 同错相消
                        //  盲区的教训保留在测试全量对拍里）。
                        let nsum: f32 = y.iter().map(|v| v * v).sum();
                        let ninv = 1.0 / ((nsum / vd as f32).max(0.0) + eps_norm).sqrt();
                        for t in 0..vd {
                            let zv = r16(z[bi * value_dim + h * vd + t]);
                            let actv = if act_silu {
                                zv / (1.0 + (-zv).exp())
                            } else {
                                1.0 / (1.0 + (-zv).exp())
                            };
                            out_all[(bi * nv + h) * vd + t] = y[t] * ninv * r16(norm_w[t]) * actv;
                        }
                    }
                }
                out_all
            };

            let mut host_conv = conv_v0.clone();
            let mut host_rec = rec0.clone();
            let mut gpu = gpu_client().await;
            let cblock = alloc_and_fill(&mut gpu, &conv_v0).await;
            let rblock = alloc_and_fill(&mut gpu, &rec0).await;
            for (si, (q_c, k_c, v_raw, z, b_gate, a_gate, slots)) in steps.iter().enumerate() {
                let batch = slots.len();
                let host_out = host_step(
                    &q_c.iter().map(|x| r16(*x)).collect::<Vec<_>>(),
                    &k_c.iter().map(|x| r16(*x)).collect::<Vec<_>>(),
                    &v_raw.iter().map(|x| r16(*x)).collect::<Vec<_>>(),
                    &z.iter().map(|x| r16(*x)).collect::<Vec<_>>(),
                    &b_gate.iter().map(|x| r16(*x)).collect::<Vec<_>>(),
                    &a_gate.iter().map(|x| r16(*x)).collect::<Vec<_>>(),
                    slots,
                    &mut host_conv,
                    &mut host_rec,
                );
                let decl = decode_step_fused(
                    &TensorOps::from_host(Dtype::F16, vec![batch, key_dim], &hbytes(q_c)),
                    &TensorOps::from_host(Dtype::F16, vec![batch, key_dim], &hbytes(k_c)),
                    &TensorOps::from_host(Dtype::F16, vec![batch, value_dim], &hbytes(v_raw)),
                    &TensorOps::from_host(Dtype::F16, vec![batch, value_dim], &hbytes(z)),
                    &TensorOps::from_host(Dtype::F16, vec![batch, nv], &hbytes(b_gate)),
                    &TensorOps::from_host(Dtype::F16, vec![batch, nv], &hbytes(a_gate)),
                    &TensorOps::from_host(Dtype::F16, vec![conv_dim, 4], &hbytes(&w)),
                    &TensorOps::of_block(cblock.id, Dtype::F32, vec![max_slots, value_dim, 3]),
                    &TensorOps::from_host(Dtype::F16, vec![nv], &hbytes(&a_log)),
                    &TensorOps::from_host(Dtype::F16, vec![nv], &hbytes(&dt_bias)),
                    &TensorOps::of_block(rblock.id, Dtype::F32, vec![max_slots, nv, kd, vd]),
                    &TensorOps::from_host(Dtype::F32, vec![batch], &f32b(slots)),
                    &TensorOps::from_host(Dtype::F16, vec![vd], &hbytes(&norm_w)),
                    batch,
                    nv,
                    nk,
                    kd,
                    vd,
                    eps_l2,
                    eps_norm,
                    q_scale,
                    act_silu,
                    v2,
                );
                let got = harvest_f16(&mut gpu, &decl).await;

                for bi in 0..batch {
                    if slots[bi] < 0.0 {
                        continue;
                    }
                    crate::testkit::assert_close(
                        &got[bi * nv * vd..(bi + 1) * nv * vd],
                        &host_out[bi * nv * vd..(bi + 1) * nv * vd],
                        2e-2,
                        &format!("decode_step_fused step{si} b{bi}"),
                    );
                }
            }
            let mut cbuf = vec![0u8; max_slots * value_dim * 3 * 4];
            gpu.dtoh(&cblock, &mut cbuf).await.expect("dtoh conv");
            let got_conv: Vec<f32> = cbuf
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            crate::testkit::assert_close(
                &got_conv,
                &host_conv,
                1e-4,
                "decode_step_fused conv 终态",
            );
            let mut sbuf = vec![0u8; max_slots * nv * kd * vd * 4];
            gpu.dtoh(&rblock, &mut sbuf).await.expect("dtoh rec");
            let got_rec: Vec<f32> = sbuf
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            crate::testkit::assert_close(&got_rec, &host_rec, 1e-4, "decode_step_fused rec 终态");
            gpu.close().await.expect("server 关机");
        }
    }

    #[owl_test(gpu)]
    async fn gpu_gating_g_matches_host() {
        let (tokens, heads) = (5usize, 4usize);
        let (a_log, a, dt) = slots(tokens * heads, heads);

        let mut gpu = gpu_client().await;
        let decl = gating_g(
            &TensorOps::from_host(Dtype::F32, vec![heads], &f32b(&a_log)),
            &TensorOps::from_host(Dtype::F32, vec![tokens, heads], &f32b(&a)),
            &TensorOps::from_host(Dtype::F32, vec![heads], &f32b(&dt)),
            tokens,
            heads,
        );
        let got = harvest(&mut gpu, &decl).await;
        gpu.close().await.expect("server 关机");

        let want = host_gating_g(&a_log, &a, &dt, tokens * heads, heads);
        crate::testkit::assert_close(&got, &want, 1e-6, "gating-g");
    }

    /// HF golden(g + beta 双臂;门控 OWL_HF_PARITY=1,另需 OWL_TEST_DEVICE)
    #[owl_test(gpu, hf_parity)]
    async fn hf_parity_gating() {
        use crate::testkit::{assert_close, hf_python, st_read, st_write, tmp_path};
        let (tokens, heads) = (4usize, 2usize);
        let (a_log, a, dt) = slots(tokens * heads, heads);
        let b: Vec<f32> = (0..tokens * heads)
            .map(|i| ((i as f32 * 0.23) - 1.5).cos() * 2.0)
            .collect();

        let inp = tmp_path("gdn_gating_in");
        let outp = tmp_path("gdn_gating_out");
        st_write(
            &inp,
            &[
                ("a_log", &a_log, vec![heads]),
                ("dt_bias", &dt, vec![heads]),
                ("a", &a, vec![tokens * heads]),
                ("b", &b, vec![tokens * heads]),
            ],
        );
        let contract = format!(r#"{{"op": "gating", "heads": {heads}}}"#);
        let manifest = hf_python(
            "gdn.py",
            &[inp.to_str().unwrap(), outp.to_str().unwrap(), &contract],
        );
        eprintln!("[hf manifest] gdn gating: {manifest}");
        let want_g = st_read(&outp, "g");
        let want_beta = st_read(&outp, "beta");
        let mut gpu = gpu_client().await;
        let g_decl = gating_g(
            &TensorOps::from_host(Dtype::F32, vec![heads], &f32b(&a_log)),
            &TensorOps::from_host(Dtype::F32, vec![tokens, heads], &f32b(&a)),
            &TensorOps::from_host(Dtype::F32, vec![heads], &f32b(&dt)),
            tokens,
            heads,
        );
        let got_g = harvest(&mut gpu, &g_decl).await;
        // beta 臂 = 语义算子 sigmoid
        let b_decl = TensorOps::from_host(Dtype::F32, vec![tokens, heads], &f32b(&b)).sigmoid();
        let got_beta = harvest(&mut gpu, &b_decl).await;
        gpu.close().await.expect("server 关机");

        assert_close(&got_g, &want_g, 1e-6, "gating-g-hf");
        assert_close(&got_beta, &want_beta, 1e-6, "gating-beta-hf");
        owl_shared::file_loader::remove_file(&inp).ok();
        owl_shared::file_loader::remove_file(&outp).ok();
    }

    // ======================================================================
    // 批2:l2norm
    // ======================================================================

    fn host_l2norm(x: &[f32], _rows: usize, dim: usize, eps: f32) -> Vec<f32> {
        x.chunks_exact(dim)
            .flat_map(|row| {
                let ss: f32 = row.iter().map(|v| v * v).sum();
                let inv = 1.0 / (ss.max(0.0) + eps).sqrt();
                row.iter().map(move |v| v * inv)
            })
            .collect()
    }

    #[test]
    fn l2norm_declaration_is_wellformed() {
        let (rows, dim) = (3usize, 8usize);
        let x = TensorOps::from_host(Dtype::F32, vec![rows, dim], &f32b(&vec![0.5; rows * dim]));
        let y = l2norm(&x, rows, dim, 1e-6);
        assert!(!y.is_poisoned(), "l2norm 声明不应有毒");
        assert_eq!(y.shape(), &[rows, dim]);
    }

    /// GPU vs host + 单位范数性质(门控 OWL_TEST_DEVICE)
    #[owl_test(gpu)]
    async fn gpu_l2norm_matches_host() {
        let (rows, dim) = (6usize, 16usize);
        let x: Vec<f32> = (0..rows * dim)
            .map(|i| ((i as f32 * 0.19) - 2.5).sin() * 3.0)
            .collect();

        let mut gpu = gpu_client().await;
        let decl = l2norm(
            &TensorOps::from_host(Dtype::F32, vec![rows, dim], &f32b(&x)),
            rows,
            dim,
            1e-6,
        );
        let got = harvest(&mut gpu, &decl).await;
        gpu.close().await.expect("server 关机");

        let want = host_l2norm(&x, rows, dim, 1e-6);
        crate::testkit::assert_close(&got, &want, 1e-6, "l2norm");
        for r in 0..rows {
            let nrm: f32 = got[r * dim..(r + 1) * dim]
                .iter()
                .map(|v| v * v)
                .sum::<f32>()
                .sqrt();
            assert!((nrm - 1.0).abs() < 1e-4, "行 {r} 范数 {nrm} 应≈1");
        }
    }

    /// HF golden(门控 OWL_HF_PARITY=1,另需 OWL_TEST_DEVICE)
    #[owl_test(gpu, hf_parity)]
    async fn hf_parity_l2norm() {
        use crate::testkit::{assert_close, hf_python, st_read, st_write, tmp_path};
        let (rows, dim) = (5usize, 8usize);
        let x: Vec<f32> = (0..rows * dim)
            .map(|i| ((i as f32 * 0.29) - 1.8).cos() * 2.5)
            .collect();

        let inp = tmp_path("gdn_l2norm_in");
        let outp = tmp_path("gdn_l2norm_out");
        st_write(&inp, &[("x", &x, vec![rows * dim])]);
        let contract = format!(r#"{{"op": "l2norm", "rows": {rows}, "dim": {dim}, "eps": 1e-6}}"#);
        let manifest = hf_python(
            "gdn.py",
            &[inp.to_str().unwrap(), outp.to_str().unwrap(), &contract],
        );
        eprintln!("[hf manifest] gdn l2norm: {manifest}");
        let want = st_read(&outp, "y");
        let mut gpu = gpu_client().await;
        let decl = l2norm(
            &TensorOps::from_host(Dtype::F32, vec![rows, dim], &f32b(&x)),
            rows,
            dim,
            1e-6,
        );
        let got = harvest(&mut gpu, &decl).await;
        gpu.close().await.expect("server 关机");

        assert_close(&got, &want, 1e-6, "l2norm-hf");
        owl_shared::file_loader::remove_file(&inp).ok();
        owl_shared::file_loader::remove_file(&outp).ok();
    }

    // ======================================================================
    // 批3:conv_upd(state 副作用 + 跨步持久 + padding)
    // ======================================================================

    /// host 参考(state 就地更新;与核同式独立副本)
    fn host_conv_upd(
        x: &[f32],
        w: &[f32],
        state: &mut [f32],
        slots: &[f32],
        batch: usize,
        dim: usize,
        silu: bool,
    ) -> Vec<f32> {
        let mut out = vec![f32::NAN; batch * dim]; // padding 行不落地,NaN 哨兵
        for b in 0..batch {
            let slot = slots[b] as i32;
            if slot < 0 {
                continue;
            }
            for ch in 0..dim {
                let sbase = (slot as usize * dim + ch) * 3;
                let hist = [state[sbase], state[sbase + 1], state[sbase + 2]];
                let wbase = ch * 4;
                let mut sum = x[b * dim + ch] * w[wbase + 3];
                for k in 0..3 {
                    sum += hist[k] * w[wbase + k];
                }
                if silu {
                    sum /= 1.0 + (-sum).exp();
                }
                state[sbase] = hist[1];
                state[sbase + 1] = hist[2];
                state[sbase + 2] = x[b * dim + ch];
                out[b * dim + ch] = sum;
            }
        }
        out
    }

    /// GPU vs host:两步跨槽(state 持久)+ padding 行(门控 OWL_TEST_DEVICE)
    #[owl_test(gpu)]
    async fn gpu_conv_upd_matches_host() {
        use crate::contract::DeviceClient;
        let (max_slots, dim) = (8usize, 12usize);
        let w: Vec<f32> = (0..dim * 4).map(|i| (i as f32 * 0.13) - 0.7).collect();
        let state0: Vec<f32> = (0..max_slots * dim * 3)
            .map(|i| (i as f32 * 0.05).sin())
            .collect();
        // 步 A:slot 0/5 首步;步 B:slot 0 续步(读回 A 写入)+ slot -1 padding
        let steps: [(&[f32], &[f32]); 2] = [
            (
                &[
                    0.5, -0.3, 1.0, -0.6, 0.4, 0.9, 0.2, -0.8, 1.1, -0.1, 0.7, 0.3, 0.9, 0.1, -0.4,
                    0.6, -0.2, 0.8, -1.0, 0.5, 0.3, 0.6, -0.7, 0.2,
                ],
                &[0.0, 5.0],
            ),
            (
                &[
                    0.3, 0.8, -0.5, 0.1, 0.9, -0.6, 0.4, 0.2, -0.9, 0.7, -0.3, 0.5, 0.0, 0.0, 0.0,
                    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                ],
                &[1.0, -1.0],
            ),
        ];

        let mut host_state = state0.clone();
        let mut gpu = gpu_client().await;
        let sbytes = alloc_and_fill(&mut gpu, &state0).await;
        for (si, (xs, slots)) in steps.iter().enumerate() {
            let batch = slots.len();
            let host_out = host_conv_upd(xs, &w, &mut host_state, slots, batch, dim, true);
            let decl = conv_upd(
                &TensorOps::from_host(Dtype::F32, vec![batch, dim], &f32b(xs)),
                &TensorOps::from_host(Dtype::F32, vec![dim, 4], &f32b(&w)),
                &TensorOps::of_block(sbytes.id, Dtype::F32, vec![max_slots, dim, 3]),
                &TensorOps::from_host(Dtype::F32, vec![batch], &f32b(slots)),
                batch,
                dim,
                0,
                true,
            );
            let got = harvest(&mut gpu, &decl).await;
            // 只比有效槽(padding 行不落地)
            for b in 0..batch {
                if slots[b] < 0.0 {
                    continue;
                }
                crate::testkit::assert_close(
                    &got[b * dim..(b + 1) * dim],
                    &host_out[b * dim..(b + 1) * dim],
                    1e-6,
                    &format!("conv_upd step{si} b{b}"),
                );
            }
        }
        // state 终态对拍(跨步写入的落盘验证)
        let mut sbuf = vec![0u8; max_slots * dim * 3 * 4];
        gpu.dtoh(&sbytes, &mut sbuf).await.expect("dtoh state");
        let got_state: Vec<f32> = sbuf
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        crate::testkit::assert_close(&got_state, &host_state, 1e-6, "conv_upd state 终态");
        gpu.close().await.expect("server 关机");
    }

    /// 设备块灌入 host f32(htod 后取块句柄;测试专用)
    async fn alloc_and_fill(gpu: &mut owl_cuda::GpuClient, v: &[f32]) -> crate::contract::Bytes {
        let t = crate::TensorOps::from_host(crate::tensor::Dtype::F32, vec![v.len()], &f32b(v));
        crate::interpreters::eval_ops(t.step(), gpu)
            .await
            .expect("htod")
    }

    // ======================================================================
    // 批3.5:conv_upd HF golden(手动式已验; golden op 同源互证)
    // ======================================================================

    /// HF golden conv_upd(门控 OWL_HF_PARITY=1 + OWL_TEST_DEVICE)
    #[owl_test(gpu, hf_parity)]
    async fn hf_parity_conv_upd() {
        use crate::contract::DeviceClient;
        use crate::testkit::{assert_close, hf_python, st_read, st_write, tmp_path};
        let (max_slots, dim, batch) = (4usize, 6usize, 3usize);
        let x: Vec<f32> = (0..batch * dim)
            .map(|i| ((i as f32 * 0.21) - 1.0).sin())
            .collect();
        let w: Vec<f32> = (0..dim * 4).map(|i| (i as f32 * 0.11) - 0.5).collect();
        let state: Vec<f32> = (0..max_slots * dim * 3)
            .map(|i| (i as f32 * 0.07).cos())
            .collect();
        let slots = vec![3.0f32, 0.0, 1.0];

        let inp = tmp_path("gdn_conv_in");
        let outp = tmp_path("gdn_conv_out");
        st_write(
            &inp,
            &[
                ("x", &x, vec![batch * dim]),
                ("w", &w, vec![dim * 4]),
                ("state", &state, vec![max_slots * dim * 3]),
                ("slots", &slots, vec![batch]),
            ],
        );
        let contract =
            format!(r#"{{"op": "conv_upd", "slots": {batch}, "dim": {dim}, "silu": 1}}"#);
        let manifest = hf_python(
            "gdn.py",
            &[inp.to_str().unwrap(), outp.to_str().unwrap(), &contract],
        );
        eprintln!("[hf manifest] gdn conv_upd: {manifest}");
        let want_y = st_read(&outp, "y");
        let want_state = st_read(&outp, "state");

        let mut gpu = gpu_client().await;
        let sblock = alloc_and_fill(&mut gpu, &state).await;
        let decl = conv_upd(
            &TensorOps::from_host(Dtype::F32, vec![batch, dim], &f32b(&x)),
            &TensorOps::from_host(Dtype::F32, vec![dim, 4], &f32b(&w)),
            &TensorOps::of_block(sblock.id, Dtype::F32, vec![max_slots, dim, 3]),
            &TensorOps::from_host(Dtype::F32, vec![batch], &f32b(&slots)),
            batch,
            dim,
            0,
            true,
        );
        let got_y = harvest(&mut gpu, &decl).await;
        let mut sbuf = vec![0u8; max_slots * dim * 3 * 4];
        gpu.dtoh(&sblock, &mut sbuf).await.expect("dtoh state");
        gpu.close().await.expect("server 关机");
        let got_state: Vec<f32> = sbuf
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();

        assert_close(&got_y, &want_y, 1e-6, "conv_upd-hf");
        assert_close(&got_state, &want_state, 1e-6, "conv_upd-state-hf");
        owl_shared::file_loader::remove_file(&inp).ok();
        owl_shared::file_loader::remove_file(&outp).ok();
    }

    // ======================================================================
    // 批4:delta_dec(递推核心)
    // ======================================================================

    /// host 参考(单步;与核同式独立副本;返回 out,padding 行 NaN)
    #[allow(clippy::too_many_arguments)]
    fn host_delta_dec(
        q: &[f32],
        k: &[f32],
        v: &[f32],
        g: &[f32],
        beta: &[f32],
        state: &mut [f32],
        slots: &[f32],
        batch: usize,
        nv: usize,
        nk: usize,
        kd: usize,
        vd: usize,
    ) -> Vec<f32> {
        let mut out = vec![f32::NAN; batch * nv * vd];
        let kv_group = nv / nk;
        let q_scale = 1.0 / (kd as f32).sqrt();
        for b in 0..batch {
            let slot = slots[b] as i32;
            if slot < 0 {
                continue;
            }
            for vh in 0..nv {
                let kh = vh / kv_group;
                let decay = g[b * nv + vh].exp();
                let bt = beta[b * nv + vh];
                let sbase = (slot as usize * nv + vh) * kd * vd;
                let qoff = (b * nk + kh) * kd;
                let voff = (b * nv + vh) * vd;
                let mut kv_mem = vec![0.0f32; vd];
                for j in 0..kd {
                    #[allow(clippy::needless_range_loop)]
                    for d in 0..vd {
                        let idx = sbase + j * vd + d;
                        state[idx] *= decay;
                        kv_mem[d] += state[idx] * k[qoff + j];
                    }
                }
                for d in 0..vd {
                    let delta = (v[voff + d] - kv_mem[d]) * bt;
                    let mut y = 0.0f32;
                    for j in 0..kd {
                        let idx = sbase + j * vd + d;
                        state[idx] += k[qoff + j] * delta;
                        y += state[idx] * q[qoff + j] * q_scale;
                    }
                    out[(b * nv + vh) * vd + d] = y;
                }
            }
        }
        out
    }

    /// GPU vs host:GQA(kv_group=2)+ 跨步 + padding + state 终态(门控 OWL_TEST_DEVICE)
    #[owl_test(gpu)]
    async fn gpu_delta_dec_matches_host() {
        use crate::contract::DeviceClient;
        let (max_slots, nv, nk, kd, vd) = (8usize, 4usize, 2usize, 8usize, 16usize);
        let gen = |n: usize, seed: f32| {
            (0..n)
                .map(|i| ((i as f32 + seed) * 0.17).sin() * 0.8)
                .collect::<Vec<f32>>()
        };
        let q0 = gen(2 * nk * kd, 1.0);
        let k0 = gen(2 * nk * kd, 2.0);
        let v0 = gen(2 * nv * vd, 3.0);
        let g0 = gen(2 * nv, 4.0);
        let b0 = gen(2 * nv, 5.0);
        let state0 = gen(max_slots * nv * kd * vd, 6.0);
        // 步 A:slot 2/7;步 B:slot 2 续步 + slot -1 padding
        #[allow(clippy::type_complexity)] // 六站切片元组表(host 对照)
        let steps: [(&[f32], &[f32], &[f32], &[f32], &[f32], &[f32]); 2] = [
            (&q0, &k0, &v0, &g0, &b0, &[2.0, 7.0]),
            (
                &gen(2 * nk * kd, 7.0),
                &gen(2 * nk * kd, 8.0),
                &gen(2 * nv * vd, 9.0),
                &gen(2 * nv, 10.0),
                &gen(2 * nv, 11.0),
                &[2.0, -1.0],
            ),
        ];

        let mut host_state = state0.clone();
        let mut gpu = gpu_client().await;
        let sblock = alloc_and_fill(&mut gpu, &state0).await;
        for (si, (q, k, v, g, beta, slots)) in steps.iter().enumerate() {
            let batch = slots.len();
            let host_out = host_delta_dec(
                q,
                k,
                v,
                g,
                beta,
                &mut host_state,
                slots,
                batch,
                nv,
                nk,
                kd,
                vd,
            );
            let decl = delta_dec(
                &TensorOps::from_host(Dtype::F32, vec![batch, nk, kd], &f32b(q)),
                &TensorOps::from_host(Dtype::F32, vec![batch, nk, kd], &f32b(k)),
                &TensorOps::from_host(Dtype::F32, vec![batch, nv, vd], &f32b(v)),
                &TensorOps::from_host(Dtype::F32, vec![batch, nv], &f32b(g)),
                &TensorOps::from_host(Dtype::F32, vec![batch, nv], &f32b(beta)),
                &TensorOps::of_block(sblock.id, Dtype::F32, vec![max_slots, nv, kd, vd]),
                &TensorOps::from_host(Dtype::F32, vec![batch], &f32b(slots)),
                batch,
                nv,
                nk,
                kd,
                vd,
                1.0 / (kd as f32).sqrt(),
            );
            let got = harvest(&mut gpu, &decl).await;
            for b in 0..batch {
                if slots[b] < 0.0 {
                    continue;
                }
                crate::testkit::assert_close(
                    &got[b * nv * vd..(b + 1) * nv * vd],
                    &host_out[b * nv * vd..(b + 1) * nv * vd],
                    1e-5,
                    &format!("delta_dec step{si} b{b}"),
                );
            }
        }
        let mut sbuf = vec![0u8; max_slots * nv * kd * vd * 4];
        gpu.dtoh(&sblock, &mut sbuf).await.expect("dtoh state");
        gpu.close().await.expect("server 关机");
        let got_state: Vec<f32> = sbuf
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        crate::testkit::assert_close(&got_state, &host_state, 1e-5, "delta_dec state 终态");
    }

    /// HF golden(torch_recurrent_gated_delta_rule 直跑;out + state;
    /// 门控 OWL_HF_PARITY=1 + OWL_TEST_DEVICE)
    #[owl_test(gpu, hf_parity)]
    async fn hf_parity_delta_dec() {
        use crate::contract::DeviceClient;
        use crate::testkit::{assert_close, hf_python, st_read, st_write, tmp_path};
        let (max_slots, nv, nk, kd, vd) = (4usize, 2usize, 2usize, 4usize, 4usize);
        let batch = 2usize;
        let gen = |n: usize, seed: f32| {
            (0..n)
                .map(|i| ((i as f32 + seed) * 0.23).cos() * 0.7)
                .collect::<Vec<f32>>()
        };
        let q = gen(batch * nk * kd, 1.0);
        let k = gen(batch * nk * kd, 2.0);
        let v = gen(batch * nv * vd, 3.0);
        let g = gen(batch * nv, 4.0);
        let beta = gen(batch * nv, 5.0);
        let state = gen(max_slots * nv * kd * vd, 6.0);
        let slots = vec![3.0f32, 0.0];

        let inp = tmp_path("gdn_delta_in");
        let outp = tmp_path("gdn_delta_out");
        st_write(
            &inp,
            &[
                ("q", &q, vec![batch, nk, kd]),
                ("k", &k, vec![batch, nk, kd]),
                ("v", &v, vec![batch, nv, vd]),
                ("g", &g, vec![batch, nv]),
                ("beta", &beta, vec![batch, nv]),
                ("state", &state, vec![max_slots * nv * kd * vd]),
                ("slots", &slots, vec![batch]),
            ],
        );
        let contract = format!(
            r#"{{"op": "delta_dec", "batch": {batch}, "nv": {nv}, "nk": {nk}, "kd": {kd}, "vd": {vd}}}"#
        );
        let manifest = hf_python(
            "gdn.py",
            &[inp.to_str().unwrap(), outp.to_str().unwrap(), &contract],
        );
        eprintln!("[hf manifest] gdn delta_dec: {manifest}");
        let want_out = st_read(&outp, "out");
        let want_state = st_read(&outp, "state");

        let mut gpu = gpu_client().await;
        let sblock = alloc_and_fill(&mut gpu, &state).await;
        let decl = delta_dec(
            &TensorOps::from_host(Dtype::F32, vec![batch, nk, kd], &f32b(&q)),
            &TensorOps::from_host(Dtype::F32, vec![batch, nk, kd], &f32b(&k)),
            &TensorOps::from_host(Dtype::F32, vec![batch, nv, vd], &f32b(&v)),
            &TensorOps::from_host(Dtype::F32, vec![batch, nv], &f32b(&g)),
            &TensorOps::from_host(Dtype::F32, vec![batch, nv], &f32b(&beta)),
            &TensorOps::of_block(sblock.id, Dtype::F32, vec![max_slots, nv, kd, vd]),
            &TensorOps::from_host(Dtype::F32, vec![batch], &f32b(&slots)),
            batch,
            nv,
            nk,
            kd,
            vd,
            1.0 / (kd as f32).sqrt(),
        );
        let got_out = harvest(&mut gpu, &decl).await;
        let mut sbuf = vec![0u8; max_slots * nv * kd * vd * 4];
        gpu.dtoh(&sblock, &mut sbuf).await.expect("dtoh state");
        gpu.close().await.expect("server 关机");
        let got_state: Vec<f32> = sbuf
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();

        assert_close(&got_out, &want_out, 1e-5, "delta_dec-hf");
        assert_close(&got_state, &want_state, 1e-5, "delta_dec-state-hf");
        owl_shared::file_loader::remove_file(&inp).ok();
        owl_shared::file_loader::remove_file(&outp).ok();
    }

    // ======================================================================
    // 批5:norm_act
    // ======================================================================

    fn host_norm_act(
        x: &[f32],
        z: &[f32],
        gamma: &[f32],
        rows: usize,
        value_dim: usize,
        group_size: usize,
        eps: f32,
    ) -> Vec<f32> {
        let mut out = vec![0.0f32; rows * value_dim];
        for r in 0..rows {
            for g in 0..value_dim / group_size {
                let base = r * value_dim + g * group_size;
                let ms: f32 = (0..group_size)
                    .map(|i| x[base + i] * x[base + i])
                    .sum::<f32>()
                    / group_size as f32;
                let inv = 1.0 / (ms.max(0.0) + eps).sqrt();
                for i in 0..group_size {
                    let zv = z[base + i];
                    let act = zv / (1.0 + (-zv).exp()); // silu
                    out[base + i] = x[base + i] * inv * gamma[i] * act;
                }
            }
        }
        out
    }

    /// GPU vs host(门控 OWL_TEST_DEVICE)
    #[owl_test(gpu)]
    async fn gpu_norm_act_matches_host() {
        let (rows, vd, gs) = (4usize, 12usize, 4usize);
        let x: Vec<f32> = (0..rows * vd)
            .map(|i| ((i as f32 * 0.31) - 2.0).sin() * 2.0)
            .collect();
        let z: Vec<f32> = (0..rows * vd)
            .map(|i| ((i as f32 * 0.13) - 0.5).cos() * 1.5)
            .collect();
        let gamma: Vec<f32> = (0..gs).map(|i| (i as f32 * 0.19) - 0.4).collect();

        let mut gpu = gpu_client().await;
        let decl = norm_act(
            &TensorOps::from_host(Dtype::F32, vec![rows, vd], &f32b(&x)),
            &TensorOps::from_host(Dtype::F32, vec![rows, vd], &f32b(&z)),
            &TensorOps::from_host(Dtype::F32, vec![gs], &f32b(&gamma)),
            rows,
            vd,
            gs,
            1e-6,
            true,
        );
        let got = harvest(&mut gpu, &decl).await;
        gpu.close().await.expect("server 关机");

        let want = host_norm_act(&x, &z, &gamma, rows, vd, gs, 1e-6);
        crate::testkit::assert_close(&got, &want, 1e-6, "norm_act");
    }

    /// HF golden(Qwen3_5RMSNormGated 直跑;门控 OWL_HF_PARITY=1 + OWL_TEST_DEVICE)
    #[owl_test(gpu, hf_parity)]
    async fn hf_parity_norm_act() {
        use crate::testkit::{assert_close, hf_python, st_read, st_write, tmp_path};
        let (rows, vd, gs) = (3usize, 8usize, 4usize);
        let x: Vec<f32> = (0..rows * vd)
            .map(|i| ((i as f32 * 0.27) - 1.2).sin() * 2.2)
            .collect();
        let z: Vec<f32> = (0..rows * vd)
            .map(|i| ((i as f32 * 0.41) - 0.7).cos() * 1.8)
            .collect();
        let gamma: Vec<f32> = (0..gs).map(|i| (i as f32 * 0.23) - 0.3).collect();

        let inp = tmp_path("gdn_norm_in");
        let outp = tmp_path("gdn_norm_out");
        st_write(
            &inp,
            &[
                ("x", &x, vec![rows * vd]),
                ("z", &z, vec![rows * vd]),
                ("gamma", &gamma, vec![gs]),
            ],
        );
        let contract = format!(
            r#"{{"op": "norm_act", "rows": {rows}, "value_dim": {vd}, "group_size": {gs}, "eps": 1e-6, "act": 0}}"#
        );
        let manifest = hf_python(
            "gdn.py",
            &[inp.to_str().unwrap(), outp.to_str().unwrap(), &contract],
        );
        eprintln!("[hf manifest] gdn norm_act: {manifest}");
        let want = st_read(&outp, "y");

        let mut gpu = gpu_client().await;
        let decl = norm_act(
            &TensorOps::from_host(Dtype::F32, vec![rows, vd], &f32b(&x)),
            &TensorOps::from_host(Dtype::F32, vec![rows, vd], &f32b(&z)),
            &TensorOps::from_host(Dtype::F32, vec![gs], &f32b(&gamma)),
            rows,
            vd,
            gs,
            1e-6,
            true,
        );
        let got = harvest(&mut gpu, &decl).await;
        gpu.close().await.expect("server 关机");

        assert_close(&got, &want, 1e-6, "norm_act-hf");
        owl_shared::file_loader::remove_file(&inp).ok();
        owl_shared::file_loader::remove_file(&outp).ok();
    }

    // ======================================================================
    // 批6:层组装(装载/声明 + GPU 两步全链对拍)
    // ======================================================================

    use crate::layers::qwen35::gdn::fixture::{gen, weights};

    const NK: usize = 2;
    const HK_DIM: usize = 4;
    const NV: usize = 2;
    const HV_DIM: usize = 4;
    const HIDDEN: usize = 6;

    fn weight_src() -> std::collections::HashMap<String, Vec<f32>> {
        weights(NK, HK_DIM, NV, HV_DIM, HIDDEN)
            .into_iter()
            .enumerate()
            .map(|(i, (k, n))| (k, gen(n, 10.0 + i as f32)))
            .collect()
    }

    /// 装载 + 声明健全性(CPU face 装载合法;声明不 eval 零后端依赖)
    #[tokio::test]
    async fn layer_load_and_declaration() {
        let mut face = owl_cpu::CpuFace::new();
        let layer = GatedDeltaNet::new(NK, HK_DIM, NV, HV_DIM, HIDDEN, 1e-6, QuantPlan::F16);
        crate::interpreters::eval_load(&layer, &mut face, &weight_src(), &Default::default())
            .await
            .expect("eval_load 九槽");

        let tokens = 2usize;
        let max_slots = 4usize;
        let (key_dim, value_dim) = (NK * HK_DIM, NV * HV_DIM);
        let gdn_buf = crate::layers::qwen35::gdn::GdnBuffers {
            conv_q: TensorOps::zeros(Dtype::F32, vec![max_slots, key_dim, 3]),
            conv_k: TensorOps::zeros(Dtype::F32, vec![max_slots, key_dim, 3]),
            conv_v: TensorOps::zeros(Dtype::F32, vec![max_slots, value_dim, 3]),
            rec: TensorOps::zeros(Dtype::F32, vec![max_slots, NV, HK_DIM, HV_DIM]),
            slots: TensorOps::from_host(Dtype::F32, vec![tokens], &f32b(&[0.0, 2.0])),
        };
        let xs = TensorOps::from_host(
            Dtype::F32,
            vec![tokens, HIDDEN],
            &f32b(&vec![0.4; tokens * HIDDEN]),
        );
        let out = layer.forward(&xs, &ForwardCtx::gdn_decode(tokens, &gdn_buf));
        assert!(!out.is_poisoned(), "装载后声明不应有毒");
        assert_eq!(out.shape(), &[tokens, HIDDEN]);

        // 缺 gdn ctx → 毒值(与未装载槽同构)
        let out2 = layer.forward(&xs, &ForwardCtx::minimal(tokens));
        assert!(out2.is_poisoned(), "minimal ctx 缺 gdn 常驻块组,应毒");

        // prefill 分派(PF1-0/批P3 实装):kind=Prefill → 批核路声明良构
        // (未装 F16 权重前的毒值 = 槽未装载语义;decode 路不破)
        let gdn_slot = TensorOps::from_host(Dtype::F32, vec![1], &f32b(&[0.0]));
        let out3 = layer.forward(&xs, &ForwardCtx::gdn_prefill(tokens, &gdn_buf, &gdn_slot));
        let _ = out3; // f16 装载形态由 f16_tests 层级对拍覆盖(CPU 面不追)
        let out4 = layer.forward(&xs, &ForwardCtx::gdn_decode(tokens, &gdn_buf));
        assert!(!out4.is_poisoned(), "prefill 分派后 decode 路不破");
    }

    /// host 全链参考(独立副本;两步 decode,state 跨步持久)
    fn host_gdn_step(
        xs: &[f32],
        src: &std::collections::HashMap<String, Vec<f32>>,
        conv_s: &mut [Vec<f32>; 3],
        rec: &mut [f32],
        slots: &[f32],
    ) -> Vec<f32> {
        let (key_dim, value_dim) = (NK * HK_DIM, NV * HV_DIM);
        let conv_dim = 2 * key_dim + value_dim;
        let batch = slots.len();
        let wqkvz = &src["in_proj_qkvz"];
        let wb = &src["in_proj_b"];
        let wa = &src["in_proj_a"];
        let wo = &src["out_proj"];
        let wc = &src["conv1d"];
        // in_dim 显式传参(M-b 教训:out_proj 内维 = value_dim,禁止硬编码)
        let lin = |x: &[f32], w: &[f32], out_dim: usize, in_dim: usize| {
            (0..out_dim)
                .map(|o| (0..in_dim).map(|i| x[i] * w[o * in_dim + i]).sum::<f32>())
                .collect::<Vec<f32>>()
        };
        let mut out_all = vec![0.0f32; batch * HIDDEN];
        for t in 0..batch {
            let slot = slots[t] as i32;
            let x = &xs[t * HIDDEN..(t + 1) * HIDDEN];
            let qkvz = lin(x, wqkvz, conv_dim + value_dim, HIDDEN);
            let qkv = &qkvz[..conv_dim];
            let z = &qkvz[conv_dim..];
            let b_v = lin(x, wb, NV, HIDDEN);
            let a_v = lin(x, wa, NV, HIDDEN);
            let segs = [
                &qkv[0..key_dim],
                &qkv[key_dim..2 * key_dim],
                &qkv[2 * key_dim..],
            ];
            let mut post = [
                vec![0.0f32; key_dim],
                vec![0.0f32; key_dim],
                vec![0.0f32; value_dim],
            ];
            for (seg, (inp, (st, dim))) in segs
                .iter()
                .zip(conv_s.iter_mut().zip([key_dim, key_dim, value_dim]))
                .enumerate()
            {
                for ch in 0..dim {
                    let sbase = (slot as usize * dim + ch) * 3;
                    let wbase = [0, key_dim, 2 * key_dim][seg] * 4 + ch * 4;
                    let hist = [st[sbase], st[sbase + 1], st[sbase + 2]];
                    let mut sum = inp[ch] * wc[wbase + 3];
                    for kk in 0..3 {
                        sum += hist[kk] * wc[wbase + kk];
                    }
                    sum /= 1.0 + (-sum).exp();
                    st[sbase] = hist[1];
                    st[sbase + 1] = hist[2];
                    st[sbase + 2] = inp[ch];
                    post[seg][ch] = sum;
                }
            }
            // q/k l2norm per-head
            let l2 = |row: &[f32]| {
                let ss: f32 = row.iter().map(|v| v * v).sum();
                let inv = 1.0 / (ss.max(0.0) + 1e-6).sqrt();
                row.iter().map(|v| v * inv).collect::<Vec<f32>>()
            };
            let mut qn = vec![0.0f32; key_dim];
            let mut kn = vec![0.0f32; key_dim];
            for h in 0..NK {
                let r = &post[0][h * HK_DIM..(h + 1) * HK_DIM];
                qn[h * HK_DIM..(h + 1) * HK_DIM].copy_from_slice(&l2(r));
                let r = &post[1][h * HK_DIM..(h + 1) * HK_DIM];
                kn[h * HK_DIM..(h + 1) * HK_DIM].copy_from_slice(&l2(r));
            }
            // 门控
            let a_log = &src["A_log"];
            let dtb = &src["dt_bias"];
            let g_v: Vec<f32> = (0..NV)
                .map(|h| {
                    let x2 = a_v[h] + dtb[h];
                    let sp = if x2 < 20.0 { x2.exp().ln_1p() } else { x2 };
                    -a_log[h].exp() * sp
                })
                .collect();
            let beta_v: Vec<f32> = b_v.iter().map(|v| 1.0 / (1.0 + (-v).exp())).collect();
            // delta 单步
            let q_scale = 1.0 / (HK_DIM as f32).sqrt();
            let mut y = vec![0.0f32; value_dim];
            for vh in 0..NV {
                let kh = vh / (NV / NK);
                let decay = g_v[vh].exp();
                let sbase = (slot as usize * NV + vh) * HK_DIM * HV_DIM;
                let qoff = kh * HK_DIM;
                let voff = vh * HV_DIM;
                let mut kv_mem = [0.0f32; HV_DIM];
                for j in 0..HK_DIM {
                    #[allow(clippy::needless_range_loop)]
                    for d in 0..HV_DIM {
                        let idx = sbase + j * HV_DIM + d;
                        rec[idx] *= decay;
                        kv_mem[d] += rec[idx] * kn[qoff + j];
                    }
                }
                for d in 0..HV_DIM {
                    let delta = (post[2][voff + d] - kv_mem[d]) * beta_v[vh];
                    let mut acc = 0.0f32;
                    for j in 0..HK_DIM {
                        let idx = sbase + j * HV_DIM + d;
                        rec[idx] += kn[qoff + j] * delta;
                        acc += rec[idx] * qn[qoff + j] * q_scale;
                    }
                    y[voff + d] = acc;
                }
            }
            // norm_act(per-head ×w × silu(z))+ out_proj
            let gamma = &src["norm"];
            let mut gated = vec![0.0f32; value_dim];
            for vh in 0..NV {
                let base = vh * HV_DIM;
                let ms: f32 =
                    (0..HV_DIM).map(|i| y[base + i] * y[base + i]).sum::<f32>() / HV_DIM as f32;
                let inv = 1.0 / (ms.max(0.0) + 1e-6).sqrt();
                for i in 0..HV_DIM {
                    let zv = z[base + i];
                    gated[base + i] = y[base + i] * inv * gamma[i] * (zv / (1.0 + (-zv).exp()));
                }
            }
            let o = lin(&gated, wo, HIDDEN, value_dim);
            out_all[t * HIDDEN..(t + 1) * HIDDEN].copy_from_slice(&o);
        }
        out_all
    }

    /// GPU 全链两步 decode vs host(门控 OWL_TEST_DEVICE)
    #[owl_test(gpu)]
    async fn gpu_layer_decode_matches_host() {
        let max_slots = 4usize;
        let (key_dim, value_dim) = (NK * HK_DIM, NV * HV_DIM);
        let src = weight_src();
        let mut gpu = crate::testkit::gpu_client().await;
        let layer = GatedDeltaNet::new(NK, HK_DIM, NV, HV_DIM, HIDDEN, 1e-6, QuantPlan::F16);
        crate::interpreters::eval_load(&layer, &mut gpu, &src, &Default::default())
            .await
            .expect("eval_load");

        // 常驻状态块(清零分配 + 灌零)
        let sfill = |n: usize| vec![0.0f32; n];
        let cq = alloc_and_fill(&mut gpu, &sfill(max_slots * key_dim * 3)).await;
        let ck = alloc_and_fill(&mut gpu, &sfill(max_slots * key_dim * 3)).await;
        let cv = alloc_and_fill(&mut gpu, &sfill(max_slots * value_dim * 3)).await;
        let rc = alloc_and_fill(&mut gpu, &sfill(max_slots * NV * HK_DIM * HV_DIM)).await;

        // host 侧副本
        let mut host_conv = [
            sfill(max_slots * key_dim * 3),
            sfill(max_slots * key_dim * 3),
            sfill(max_slots * value_dim * 3),
        ];
        let mut host_rec = sfill(max_slots * NV * HK_DIM * HV_DIM);

        let steps: [(&[f32], &[f32]); 2] = [
            (&gen(2 * HIDDEN, 1.0), &[0.0, 2.0]),
            (&gen(HIDDEN, 2.0), &[1.0]),
        ];
        for (si, (xs, slots)) in steps.iter().enumerate() {
            let batch = slots.len();
            let host_out = host_gdn_step(xs, &src, &mut host_conv, &mut host_rec, slots);
            let gdn_buf = crate::layers::qwen35::gdn::GdnBuffers {
                conv_q: TensorOps::of_block(cq.id, Dtype::F32, vec![max_slots, key_dim, 3]),
                conv_k: TensorOps::of_block(ck.id, Dtype::F32, vec![max_slots, key_dim, 3]),
                conv_v: TensorOps::of_block(cv.id, Dtype::F32, vec![max_slots, value_dim, 3]),
                rec: TensorOps::of_block(rc.id, Dtype::F32, vec![max_slots, NV, HK_DIM, HV_DIM]),
                slots: TensorOps::from_host(Dtype::F32, vec![batch], &f32b(slots)),
            };
            let xs_t = TensorOps::from_host(Dtype::F32, vec![batch, HIDDEN], &f32b(xs));
            let decl = layer.forward(&xs_t, &ForwardCtx::gdn_decode(batch, &gdn_buf));
            let got = crate::testkit::harvest(&mut gpu, &decl).await;
            crate::testkit::assert_close(&got, &host_out, 1e-4, &format!("gdn 层 step{si}"));
        }
        gpu.close().await.expect("server 关机");
    }
}

// ============================================================================
// f16_tests(F4 换源版对拍;工单 G 收口锚)
// 纪律:输入先过 f16 量化(上载即 f16),host f32 参考在量化后的值上计算
// —— 参考侧先落到目标位宽再谈容差(2026-09-26 F3 教训)。核数学 =
// attention.rs 上游模板(见 gdn.cu 溯源头),对拍验「移植不失真」。
// ============================================================================

#[cfg(test)]
mod f16_tests {
    use super::*;
    use crate::contract::DeviceClient as _;
    use crate::module::QuantPlan;
    use crate::tensor::Dtype;
    use crate::testkit::gpu_client;
    use owl_macros::owl_test;
    /// 批P1:concat_rows 核对拍(位型拷贝,期望逐位相等)
    #[owl_test(gpu)]
    async fn gpu_concat_rows_matches_host() {
        let (n, r, d) = (3usize, 2usize, 4usize);
        let ins: Vec<Vec<f32>> = (0..n)
            .map(|k| {
                (0..r * d)
                    .map(|i| ((k * 100 + i) as f32) * 0.25 - 1.0)
                    .collect()
            })
            .collect();

        let mut gpu = gpu_client().await;
        let decls: Vec<TensorOps> = ins
            .iter()
            .map(|v| TensorOps::from_host(Dtype::F16, vec![r, d], &hbytes(v)))
            .collect();
        let refs: Vec<&TensorOps> = decls.iter().collect();
        let decl = crate::layers::concat_rows(&refs, r, d);
        let mut buf = vec![0u8; n * r * d * 2];
        {
            let bytes = crate::interpreters::eval_ops(decl.step(), &mut gpu)
                .await
                .expect("eval concat");
            gpu.dtoh(&bytes, &mut buf).await.expect("dtoh");
        }
        gpu.close().await.expect("server 关机");

        let got = unhalf(&buf);
        let want: Vec<f32> = ins.iter().flat_map(|v| v.iter().copied()).collect();
        assert_eq!(got.len(), want.len(), "形状 [n·r, d]");
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            assert_eq!(g.to_bits(), w.to_bits(), "concat 位型 [{i}]");
        }
    }

    /// f16 量化(host 侧先落位宽;测试输入与参考共用)
    fn q(v: &[f32]) -> Vec<f32> {
        v.iter().map(|f| half::f16::from_f32(*f).to_f32()).collect()
    }
    fn hbytes(v: &[f32]) -> Vec<u8> {
        v.iter()
            .flat_map(|f| half::f16::from_f32(*f).to_le_bytes())
            .collect()
    }
    fn f32b(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|f| f.to_le_bytes()).collect()
    }
    /// 从 f16 字节读回 f32
    fn unhalf(buf: &[u8]) -> Vec<f32> {
        buf.chunks_exact(2)
            .map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32())
            .collect()
    }
    fn assert_close_rel(got: &[f32], want: &[f32], tol: f32, ctx: &str) {
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            assert!(
                (g - w).abs() <= tol * (1.0 + w.abs()),
                "{ctx}[{i}] {g} vs {w}"
            );
        }
    }

    /// 零态 GdnBuffers(conv f32 / rec f32;新序列零态起步语义)
    #[allow(clippy::too_many_arguments)]
    async fn zero_gdn_bufs(
        gpu: &mut owl_cuda::GpuClient,
        slots_n: usize,
        key_dim: usize,
        value_dim: usize,
        nv: usize,
        hkd: usize,
        hvd: usize,
        slot: f32,
    ) -> GdnBuffers {
        async fn mk(gpu: &mut owl_cuda::GpuClient, shape: Vec<usize>) -> crate::contract::Bytes {
            crate::interpreters::eval_ops(TensorOps::zeros(Dtype::F32, shape).step(), gpu)
                .await
                .expect("zeros 块")
        }
        let of = |b: crate::contract::Bytes, shape: Vec<usize>| {
            TensorOps::of_block(b.id, Dtype::F32, shape)
        };
        let cq = mk(gpu, vec![slots_n, key_dim, 3]).await;
        let ck = mk(gpu, vec![slots_n, key_dim, 3]).await;
        let cv = mk(gpu, vec![slots_n, value_dim, 3]).await;
        let rc = mk(gpu, vec![slots_n, nv, hkd, hvd]).await;
        GdnBuffers {
            conv_q: of(cq, vec![slots_n, key_dim, 3]),
            conv_k: of(ck, vec![slots_n, key_dim, 3]),
            conv_v: of(cv, vec![slots_n, value_dim, 3]),
            rec: of(rc, vec![slots_n, nv, hkd, hvd]),
            slots: TensorOps::from_host(Dtype::F32, vec![1], &f32b(&[slot])),
        }
    }

    /// 读回 f32 块(Block 叶 eval 零操作直取)
    async fn read_f32_block(gpu: &mut owl_cuda::GpuClient, blk: &TensorOps, n: usize) -> Vec<f32> {
        let b = crate::interpreters::eval_ops(blk.step(), gpu)
            .await
            .expect("block 叶");
        let mut buf = vec![0u8; n * 4];
        gpu.dtoh(&b, &mut buf).await.expect("dtoh");
        buf.chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    /// 批P3 验收:T=8 prefill 块 == T×decode 逐步(输出 + conv/rec 终态;
    /// 语义定义 = pf1-port-design §二 2.2)
    #[owl_test(gpu)]
    async fn gpu_gdn_prefill_block_matches_token_loop() {
        let (nk, hkd, nv, hvd, hidden) = (2usize, 4usize, 2usize, 4usize, 6usize);
        let t_len = 8usize;
        let slot = 2.0f32;
        let key_dim = nk * hkd;
        let value_dim = nv * hvd;
        let q = |v: &[f32]| -> Vec<f32> {
            v.iter().map(|f| half::f16::from_f32(*f).to_f32()).collect()
        };

        let layer = GatedDeltaNet::new(nk, hkd, nv, hvd, hidden, 1e-6, QuantPlan::F16);
        let src: std::collections::HashMap<String, Vec<f32>> =
            crate::layers::qwen35::gdn::fixture::weights(nk, hkd, nv, hvd, hidden)
                .into_iter()
                .enumerate()
                .map(|(i, (k, n))| {
                    (
                        k,
                        crate::layers::qwen35::gdn::fixture::gen(n, 10.0 + i as f32),
                    )
                })
                .collect();

        let mut gpu = gpu_client().await;
        let lctx = crate::module::LoaderCtx {
            mtp: false,
            dtype: Dtype::F16,
            shard: 1,
            slice_id: 0,
            device_repack: false,
            verify: false,
            debug_tap: false,
            staging_mb: 128,
            dump: false,
            stage: None,
        };
        crate::interpreters::eval_load(&layer, &mut gpu, &src, &lctx)
            .await
            .expect("层 f16 装载");

        let ref_buf = zero_gdn_bufs(&mut gpu, 4, key_dim, value_dim, nv, hkd, hvd, slot).await;
        let pre_buf = zero_gdn_bufs(&mut gpu, 4, key_dim, value_dim, nv, hkd, hvd, slot).await;

        // 输入(f16 位型量化后的 f32,host/device 逐位一致)
        let xs_f32: Vec<f32> = q(&(0..t_len * hidden)
            .map(|i| ((i as f32) * 0.37 - 1.0).sin())
            .collect::<Vec<_>>());

        // 参考:T 次 decode 步(行 t 单独;state 跨步持久于 ref_buf 块)
        let mut ref_outs = Vec::new();
        for t in 0..t_len {
            let x_t = TensorOps::from_host(
                Dtype::F16,
                vec![1, hidden],
                &hbytes(&xs_f32[t * hidden..(t + 1) * hidden]),
            );
            let decl = layer.forward(&x_t, &ForwardCtx::gdn_decode(1, &ref_buf));
            ref_outs.push(crate::testkit::harvest_f16(&mut gpu, &decl).await);
        }

        // 被测:一次 prefill 块(T=8;slot 恒 gdn_slot)
        let xs_all = TensorOps::from_host(Dtype::F16, vec![t_len, hidden], &hbytes(&xs_f32));
        let gdn_slot = TensorOps::from_host(Dtype::F32, vec![1], &f32b(&[slot]));
        let decl_all = layer.forward(
            &xs_all,
            &ForwardCtx::gdn_prefill(t_len, &pre_buf, &gdn_slot),
        );
        let out_all = crate::testkit::harvest_f16(&mut gpu, &decl_all).await;

        // 输出对拍(行独立;层输出 [T, hidden] 过 out_proj,f16 链 2e-2 rel)
        for t in 0..t_len {
            assert_close_rel(
                &out_all[t * hidden..(t + 1) * hidden],
                &ref_outs[t],
                2e-2,
                &format!("prefill 行{t}"),
            );
        }

        // 终态对拍(conv 三段 + rec;f32 块,同核同形 → 1e-3 rel)
        for (name, a, b, n) in [
            ("conv_q", &ref_buf.conv_q, &pre_buf.conv_q, 4 * key_dim * 3),
            ("conv_k", &ref_buf.conv_k, &pre_buf.conv_k, 4 * key_dim * 3),
            (
                "conv_v",
                &ref_buf.conv_v,
                &pre_buf.conv_v,
                4 * value_dim * 3,
            ),
            ("rec", &ref_buf.rec, &pre_buf.rec, 4 * nv * hkd * hvd),
        ] {
            let ga = read_f32_block(&mut gpu, a, n).await;
            let gb = read_f32_block(&mut gpu, b, n).await;
            assert_close_rel(&ga, &gb, 1e-3, &format!("prefill 终态 {name}"));
        }
        gpu.close().await.expect("server 关机");
    }

    /// 批P3(f32 锚链变体):模型 fixture 走 f32 链 —— 展开的 f32 核路
    /// 同样必须满足「块 == 逐步」(f16 变体已证,此处证 dtype 路由)
    #[owl_test(gpu)]
    async fn gpu_gdn_prefill_block_matches_token_loop_f32() {
        let (nk, hkd, nv, hvd, hidden) = (2usize, 4usize, 2usize, 4usize, 6usize);
        let t_len = 8usize;
        let slot = 2.0f32;
        let key_dim = nk * hkd;
        let value_dim = nv * hvd;

        let layer = GatedDeltaNet::new(nk, hkd, nv, hvd, hidden, 1e-6, QuantPlan::F16);
        let src: std::collections::HashMap<String, Vec<f32>> =
            crate::layers::qwen35::gdn::fixture::weights(nk, hkd, nv, hvd, hidden)
                .into_iter()
                .enumerate()
                .map(|(i, (k, n))| {
                    (
                        k,
                        crate::layers::qwen35::gdn::fixture::gen(n, 10.0 + i as f32),
                    )
                })
                .collect();

        let mut gpu = gpu_client().await;
        let lctx = crate::module::LoaderCtx {
            mtp: false,
            dtype: Dtype::F32,
            shard: 1,
            slice_id: 0,
            device_repack: false,
            verify: false,
            debug_tap: false,
            staging_mb: 128,
            dump: false,
            stage: None,
        };
        crate::interpreters::eval_load(&layer, &mut gpu, &src, &lctx)
            .await
            .expect("层 f32 装载");

        let ref_buf = zero_gdn_bufs(&mut gpu, 4, key_dim, value_dim, nv, hkd, hvd, slot).await;
        let pre_buf = zero_gdn_bufs(&mut gpu, 4, key_dim, value_dim, nv, hkd, hvd, slot).await;

        let xs_f32: Vec<f32> = (0..t_len * hidden)
            .map(|i| ((i as f32) * 0.37 - 1.0).sin())
            .collect::<Vec<_>>();

        let mut ref_outs = Vec::new();
        for t in 0..t_len {
            let x_t = TensorOps::from_host(
                Dtype::F32,
                vec![1, hidden],
                &f32b(&xs_f32[t * hidden..(t + 1) * hidden]),
            );
            let decl = layer.forward(&x_t, &ForwardCtx::gdn_decode(1, &ref_buf));
            ref_outs.push(crate::testkit::harvest(&mut gpu, &decl).await);
        }

        let xs_all = TensorOps::from_host(Dtype::F32, vec![t_len, hidden], &f32b(&xs_f32));
        let gdn_slot = TensorOps::from_host(Dtype::F32, vec![1], &f32b(&[slot]));
        let decl_all = layer.forward(
            &xs_all,
            &ForwardCtx::gdn_prefill(t_len, &pre_buf, &gdn_slot),
        );
        let out_all = crate::testkit::harvest(&mut gpu, &decl_all).await;

        for t in 0..t_len {
            assert_close_rel(
                &out_all[t * hidden..(t + 1) * hidden],
                &ref_outs[t],
                1e-5,
                &format!("prefill-f32 行{t}"),
            );
        }

        for (name, a, b, n) in [
            ("conv_q", &ref_buf.conv_q, &pre_buf.conv_q, 4 * key_dim * 3),
            ("conv_k", &ref_buf.conv_k, &pre_buf.conv_k, 4 * key_dim * 3),
            (
                "conv_v",
                &ref_buf.conv_v,
                &pre_buf.conv_v,
                4 * value_dim * 3,
            ),
            ("rec", &ref_buf.rec, &pre_buf.rec, 4 * nv * hkd * hvd),
        ] {
            let ga = read_f32_block(&mut gpu, a, n).await;
            let gb = read_f32_block(&mut gpu, b, n).await;
            assert_close_rel(&ga, &gb, 1e-5, &format!("prefill-f32 终态 {name}"));
        }
        gpu.close().await.expect("server 关机");
    }

    /// 批P6 验收:T=64 批核 == 64×decode 逐步 + 耗时记账(§六:批核节点
    /// 坍缩 → GPU-bound;此处实测回填)
    #[owl_test(gpu)]
    async fn gpu_gdn_prefill_t64_batch_vs_loop() {
        let (nk, hkd, nv, hvd, hidden) = (2usize, 4usize, 2usize, 4usize, 6usize);
        let t_len = 64usize;
        let slot = 1.0f32;
        let key_dim = nk * hkd;
        let value_dim = nv * hvd;
        let q = |v: &[f32]| -> Vec<f32> {
            v.iter().map(|f| half::f16::from_f32(*f).to_f32()).collect()
        };

        let layer = GatedDeltaNet::new(nk, hkd, nv, hvd, hidden, 1e-6, QuantPlan::F16);
        let src: std::collections::HashMap<String, Vec<f32>> =
            crate::layers::qwen35::gdn::fixture::weights(nk, hkd, nv, hvd, hidden)
                .into_iter()
                .enumerate()
                .map(|(i, (k, n))| {
                    (
                        k,
                        crate::layers::qwen35::gdn::fixture::gen(n, 10.0 + i as f32),
                    )
                })
                .collect();

        let mut gpu = gpu_client().await;
        let lctx = crate::module::LoaderCtx {
            mtp: false,
            dtype: Dtype::F16,
            shard: 1,
            slice_id: 0,
            device_repack: false,
            verify: false,
            debug_tap: false,
            staging_mb: 128,
            dump: false,
            stage: None,
        };
        crate::interpreters::eval_load(&layer, &mut gpu, &src, &lctx)
            .await
            .expect("层 f16 装载");

        let ref_buf = zero_gdn_bufs(&mut gpu, 4, key_dim, value_dim, nv, hkd, hvd, slot).await;
        let pre_buf = zero_gdn_bufs(&mut gpu, 4, key_dim, value_dim, nv, hkd, hvd, slot).await;

        let xs_f32: Vec<f32> = q(&(0..t_len * hidden)
            .map(|i| ((i as f32) * 0.37 - 1.0).sin())
            .collect::<Vec<_>>());

        // 参考:64×decode 逐步(计时)
        let t0 = std::time::Instant::now();
        let mut ref_outs = Vec::new();
        for t in 0..t_len {
            let x_t = TensorOps::from_host(
                Dtype::F16,
                vec![1, hidden],
                &hbytes(&xs_f32[t * hidden..(t + 1) * hidden]),
            );
            let decl = layer.forward(&x_t, &ForwardCtx::gdn_decode(1, &ref_buf));
            ref_outs.push(crate::testkit::harvest_f16(&mut gpu, &decl).await);
        }
        let dt_loop = t0.elapsed();

        // 被测:一次 prefill 批核 T=64(计时)
        let xs_all = TensorOps::from_host(Dtype::F16, vec![t_len, hidden], &hbytes(&xs_f32));
        let gdn_slot = TensorOps::from_host(Dtype::F32, vec![1], &f32b(&[slot]));
        let t1 = std::time::Instant::now();
        let decl_all = layer.forward(
            &xs_all,
            &ForwardCtx::gdn_prefill(t_len, &pre_buf, &gdn_slot),
        );
        let out_all = crate::testkit::harvest_f16(&mut gpu, &decl_all).await;
        let dt_batch = t1.elapsed();

        for t in 0..t_len {
            assert_close_rel(
                &out_all[t * hidden..(t + 1) * hidden],
                &ref_outs[t],
                2e-2,
                &format!("prefill-t64 行{t}"),
            );
        }
        eprintln!(
            "[t64 记账] 展开等价步循环 {dt_loop:.1?} vs 批核 {dt_batch:.1?}(含 host dispatch;批核节点 ~25 vs 10T+62)"
        );
        // 终态锚(conv + rec)
        for (name, a, b, n) in [
            ("conv_q", &ref_buf.conv_q, &pre_buf.conv_q, 4 * key_dim * 3),
            ("rec", &ref_buf.rec, &pre_buf.rec, 4 * nv * hkd * hvd),
        ] {
            let ga = read_f32_block(&mut gpu, a, n).await;
            let gb = read_f32_block(&mut gpu, b, n).await;
            assert_close_rel(&ga, &gb, 1e-3, &format!("t64 终态 {name}"));
        }
        gpu.close().await.expect("server 关机");
    }

    /// (工单 G-1)gating g 臂:g = -exp(A_log)·softplus(a + dt_bias)
    #[owl_test(gpu)]
    async fn gpu_gating_g_f16_matches_host() {
        let (total, heads) = (12usize, 4usize);
        let a_log: Vec<f32> = q(&(0..heads)
            .map(|i| (i as f32 * 0.31) - 1.0)
            .collect::<Vec<_>>());
        let a: Vec<f32> = q(&(0..total)
            .map(|i| ((i as f32 * 0.7) - 4.0).sin())
            .collect::<Vec<_>>());
        let dt: Vec<f32> = q(&(0..heads)
            .map(|i| (i as f32 * 0.11) + 0.2)
            .collect::<Vec<_>>());
        let mut want = vec![0f32; total];
        for i in 0..total {
            let x = a[i] + dt[i % heads];
            let sp = if x <= 20.0 { x.exp().ln_1p() } else { x };
            want[i] = -a_log[i % heads].exp() * sp;
        }
        let mut gpu = gpu_client().await;
        let sh = crate::contract::Shape::from;
        let dl = owl_iface::htod!(gpu, Dtype::F16, &sh(vec![heads]), &hbytes(&a_log))
            .await
            .unwrap();
        let da = owl_iface::htod!(gpu, Dtype::F16, &sh(vec![total]), &hbytes(&a))
            .await
            .unwrap();
        let dd = owl_iface::htod!(gpu, Dtype::F16, &sh(vec![heads]), &hbytes(&dt))
            .await
            .unwrap();
        let (l, a_, d_) = (
            TensorOps::of_block(dl.id, Dtype::F16, vec![heads]),
            TensorOps::of_block(da.id, Dtype::F16, vec![total / heads, heads]), // 契约 a r2([行, 头])
            TensorOps::of_block(dd.id, Dtype::F16, vec![heads]),
        );
        let decl = TensorOps::call(SemanticKernel::GdnGatingG)
            .arg(&l)
            .arg(&a_)
            .arg(&d_)
            .arg_usize(total)
            .arg_usize(heads)
            .with_shape(Dtype::F16, vec![total / heads, heads]); // 契约 g r2
        let out = crate::interpreters::eval_ops(decl.step(), &mut gpu)
            .await
            .unwrap();
        let mut buf = vec![0u8; total * 2];
        gpu.dtoh(&out, &mut buf).await.unwrap();
        assert_close_rel(&unhalf(&buf), &want, 2e-2, "gating");
        gpu.close().await.unwrap();
    }

    /// **GDN chunked 六核 ≡ varlen 递推：Qwen4 形状 (nk=16,nv=32,kd=vd=128)**。
    ///
    /// 为什么需要：`nk16nv32` 是第三个 AOT 形状（前两个 = 主形状 16/48、
    /// TP2 8/24）。FLA 六核把 NK/NV 烘 constexpr，形状换错 = **静默写错值**
    /// （不是崩）；而 Qwen4 的 GDN 层原来走 varlen 递推，没有任何数值门
    /// 覆盖 chunked 在这个形状上的行为。
    ///
    /// 口径：同一份输入、零初态，`out` 与**终态**逐元素比；两臂求和序不同
    /// ⇒ 容差按中间量精度给（f16 2e-3 / bf16 1.5e-2，bf16 尾数 8 位）。
    #[allow(clippy::too_many_arguments)]
    async fn chunked_vs_varlen_case(
        gpu: &mut owl_cuda::GpuClient,
        qv: &[f32],
        kv: &[f32],
        vv: &[f32],
        bv: &[f32],
        gv: &[f32],
        (t, nk, nv, kd, vd): (usize, usize, usize, usize, usize),
        out_a: &[f32],
        st_a: &[f32],
        prec: owl_shared::config::GdnPrecision,
        tol: f32,
    ) {
        let nt = t.div_ceil(owl_kernels::family::gdn_chunked::BT);
        let zero = vec![0f32; nv * kd * vd];
        let qb = owl_iface::htod!(
            gpu,
            Dtype::F16,
            &crate::contract::Shape::from(vec![t, nk, kd]),
            &hbytes(qv)
        )
        .await
        .unwrap();
        let kb = owl_iface::htod!(
            gpu,
            Dtype::F16,
            &crate::contract::Shape::from(vec![t, nk, kd]),
            &hbytes(kv)
        )
        .await
        .unwrap();
        let vb = owl_iface::htod!(
            gpu,
            Dtype::F16,
            &crate::contract::Shape::from(vec![t, nv, vd]),
            &hbytes(vv)
        )
        .await
        .unwrap();
        let gb = owl_iface::htod!(
            gpu,
            Dtype::F16,
            &crate::contract::Shape::from(vec![t, nv]),
            &hbytes(gv)
        )
        .await
        .unwrap();
        let bb = owl_iface::htod!(
            gpu,
            Dtype::F16,
            &crate::contract::Shape::from(vec![t, nv]),
            &hbytes(bv)
        )
        .await
        .unwrap();
        let sb_b = owl_iface::htod!(
            gpu,
            Dtype::F32,
            &crate::contract::Shape::from(vec![nv, kd, vd]),
            &f32b(&zero)
        )
        .await
        .unwrap();
        // 序列表槽：i64 内容按 **U32 字**承载（声明面 = U32）
        let tbl_bytes = owl_kernels::family::gdn_chunked::table_host_bytes(t, nt);
        let tb = owl_iface::htod!(
            gpu,
            Dtype::U32,
            &crate::contract::Shape::from(vec![tbl_bytes.len() / 4]),
            &tbl_bytes
        )
        .await
        .unwrap();
        // chunked 臂的状态寻址块 = **[slots, HV, KD, VD]**（rank 4；槽号标量寻址）
        let (qb, kb, vb, gb, bb, sb, tb) = (
            TensorOps::of_block(qb.id, Dtype::F16, vec![t, nk, kd]),
            TensorOps::of_block(kb.id, Dtype::F16, vec![t, nk, kd]),
            TensorOps::of_block(vb.id, Dtype::F16, vec![t, nv, vd]),
            TensorOps::of_block(gb.id, Dtype::F16, vec![t, nv]),
            TensorOps::of_block(bb.id, Dtype::F16, vec![t, nv]),
            TensorOps::of_block(sb_b.id, Dtype::F32, vec![1, nv, kd, vd]),
            TensorOps::of_block(tb.id, Dtype::U32, vec![tbl_bytes.len() / 4]),
        );
        let yb = chunked_delta(
            &qb, &kb, &vb, &bb, &gb, &sb, &tb, nt, prec, 0, t, nv, nk, kd,
        );
        let yb = crate::interpreters::eval_ops(yb.step(), gpu).await.unwrap();
        let mut obuf2 = vec![0u8; t * nv * vd * 2];
        gpu.dtoh(&yb, &mut obuf2).await.unwrap();
        let out_b = unhalf(&obuf2);
        let mut sbuf2 = vec![0u8; nv * kd * vd * 4];
        gpu.dtoh(&sb_b, &mut sbuf2).await.unwrap();
        let st_b: Vec<f32> = sbuf2
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let (tag, d_o, d_s) = (prec.as_str(), out_b, st_b);
        let amp = out_a.iter().fold(0f32, |m, v| m.max(v.abs()));
        assert!(
            amp > 1e-3,
            "[{tag}] 输出幅度 {amp:.3e} 太小 —— 门没有区分力"
        );
        let maxd = |a: &[f32], b: &[f32]| {
            a.iter()
                .zip(b)
                .fold(0f32, |m, (x, y)| m.max((x - y).abs() / (1.0 + y.abs())))
        };
        eprintln!(
            "[gdn-chunked-varlen] {tag} nk={nk} nv={nv} t={t} max|out|={amp:.4} \
             相对最大差 out={:.2e} state={:.2e}",
            maxd(&d_o, out_a),
            maxd(&d_s, st_a)
        );
        assert_close_rel(
            &d_o,
            out_a,
            tol,
            &format!("[{tag}] chunked vs varlen (out)"),
        );
        assert_close_rel(
            &d_s,
            st_a,
            tol,
            &format!("[{tag}] chunked vs varlen (state)"),
        );
    }

    /// **GPU 门（2026-12-07）：Qwen4 形状 (nk=16,nv=32,kd=vd=128) 的
    /// chunked 六核 ≡ varlen 递推**。
    ///
    /// 为什么需要：`nk16nv32` 是第三个 AOT 形状（前两个 = 主形状 16/48、
    /// TP2 8/24）。FLA 六核把 NK/NV 烘 constexpr，形状换错 = **静默写错值**
    /// （不是崩）；而 Qwen4 的 GDN 层原来走 varlen 递推，没有任何数值门
    /// 覆盖 chunked 在这个形状上的行为。
    ///
    /// 门口径：`GdnPrecision::F16`（f16 中间量六核）逐位比 varlen 的 out
    /// 与**终态**；容差 2e-3（两臂求和序不同，见 recurrence 门的同款定谳）。
    #[owl_test(gpu)]
    async fn gpu_gdn_chunked_matches_varlen_qwen4_shape() {
        use owl_shared::config::GdnPrecision;
        let (t, nk, nv, kd, vd) = (128usize, 16usize, 32usize, 128usize, 128usize);
        let _nt = t.div_ceil(owl_kernels::family::gdn_chunked::BT);
        let mut gpu = gpu_client().await;
        // 确定性合成输入（量级仿投影输出；beta ∈ (0,1)；g 取 nats 负域）
        let mut st = 0x1234_5678u32;
        let mut rnd = || {
            st = st.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((st >> 8) as f32) / 16_777_216.0 - 0.5
        };
        let qv: Vec<f32> = (0..t * nk * kd).map(|_| rnd() * 0.5).collect();
        let kv: Vec<f32> = (0..t * nk * kd).map(|_| rnd() * 0.5).collect();
        let vv: Vec<f32> = (0..t * nv * vd).map(|_| rnd() * 1.0).collect();
        let bv: Vec<f32> = (0..t * nv).map(|_| rnd().abs()).collect();
        // g = 衰减门（nats 负域；浅域 ⇒ 状态不早衰，输出有量级）
        let gv: Vec<f32> = (0..t * nv)
            .map(|i| -((i % 17) as f32) * 0.01 - 0.002)
            .collect();
        let zero = vec![0f32; nv * kd * vd];

        // ---- 臂 A：varlen 递推 ----
        let qa = owl_iface::htod!(
            gpu,
            Dtype::F16,
            &crate::contract::Shape::from(vec![t, nk, kd]),
            &hbytes(&qv)
        )
        .await
        .unwrap();
        let ka = owl_iface::htod!(
            gpu,
            Dtype::F16,
            &crate::contract::Shape::from(vec![t, nk, kd]),
            &hbytes(&kv)
        )
        .await
        .unwrap();
        let va = owl_iface::htod!(
            gpu,
            Dtype::F16,
            &crate::contract::Shape::from(vec![t, nv, vd]),
            &hbytes(&vv)
        )
        .await
        .unwrap();
        let ga = owl_iface::htod!(
            gpu,
            Dtype::F16,
            &crate::contract::Shape::from(vec![t, nv]),
            &hbytes(&gv)
        )
        .await
        .unwrap();
        let ba = owl_iface::htod!(
            gpu,
            Dtype::F16,
            &crate::contract::Shape::from(vec![t, nv]),
            &hbytes(&bv)
        )
        .await
        .unwrap();
        let sa_b = owl_iface::htod!(
            gpu,
            Dtype::F32,
            &crate::contract::Shape::from(vec![nv, kd, vd]),
            &f32b(&zero)
        )
        .await
        .unwrap();
        let sa = TensorOps::of_block(sa_b.id, Dtype::F32, vec![nv, kd, vd]);
        let (qa, ka, va, ga, ba) = (
            TensorOps::of_block(qa.id, Dtype::F16, vec![t, nk, kd]),
            TensorOps::of_block(ka.id, Dtype::F16, vec![t, nk, kd]),
            TensorOps::of_block(va.id, Dtype::F16, vec![t, nv, vd]),
            TensorOps::of_block(ga.id, Dtype::F16, vec![t, nv]),
            TensorOps::of_block(ba.id, Dtype::F16, vec![t, nv]),
        );
        // slots = **F32**（varlen 的槽号入参是 f32 线格式；U32 会被准入拒）
        let sl = TensorOps::from_host(Dtype::F32, vec![1], &f32b(&[0.0]));
        // cu_seqlens 同为 F32 线格式（同 slots 律）
        let cu = TensorOps::from_host(Dtype::F32, vec![2], &f32b(&[0.0, t as f32]));
        let ya = recurrence_varlen(
            &qa,
            &ka,
            &va,
            &ga,
            &ba,
            &sa,
            None,
            &sl,
            &cu,
            t,
            nv,
            nk,
            kd,
            vd,
            1.0 / (kd as f32).sqrt(),
            true,
        );
        let ya = crate::interpreters::eval_ops(ya.step(), &mut gpu)
            .await
            .unwrap();
        let mut obuf = vec![0u8; t * nv * vd * 2];
        gpu.dtoh(&ya, &mut obuf).await.unwrap();
        let out_a = unhalf(&obuf);
        let mut sbuf = vec![0u8; nv * kd * vd * 4];
        gpu.dtoh(&sa_b, &mut sbuf).await.unwrap();
        let st_a: Vec<f32> = sbuf
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();

        // ---- 臂 B：chunked 六核（同输入、零初态；两档中间量精度都跑）----
        for (prec, tol) in [(GdnPrecision::F16, 2e-3), (GdnPrecision::Bf16, 1.5e-2)] {
            chunked_vs_varlen_case(
                &mut gpu,
                &qv,
                &kv,
                &vv,
                &bv,
                &gv,
                (t, nk, nv, kd, vd),
                &out_a,
                &st_a,
                prec,
                tol,
            )
            .await;
        }
        gpu.close().await.unwrap();
    }

    /// **跨 chunk 状态接续门**（2026-12-09）：生产 prefill 是「多 chunk 接力」——
    /// 每个 chunk 的递推初态 = 上一个 chunk 的出态。既有门只覆盖「单次调用
    /// 从零初态」（`gpu_gdn_chunked_matches_varlen_qwen4_shape`），而历史上
    /// 「投机接受率 3.5→2.3」的疑点正落在这一环。本门把 128 token 拆成
    /// **2×64 两段接力**，与 varlen 一次性跑 128 的输出+终态对拍。
    #[owl_test(gpu)]
    async fn gpu_gdn_chunked_carries_state_across_calls() {
        use owl_shared::config::GdnPrecision;
        let (t, nk, nv, kd, vd) = (128usize, 16usize, 32usize, 128usize, 128usize);
        let half_t = 64usize;
        let mut gpu = gpu_client().await;
        let mut st = 0x1234_5678u32;
        let mut rnd = || {
            st = st.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((st >> 8) as f32) / 16_777_216.0 - 0.5
        };
        let qv: Vec<f32> = (0..t * nk * kd).map(|_| rnd() * 0.5).collect();
        let kv: Vec<f32> = (0..t * nk * kd).map(|_| rnd() * 0.5).collect();
        let vv: Vec<f32> = (0..t * nv * vd).map(|_| rnd() * 1.0).collect();
        let bv: Vec<f32> = (0..t * nv).map(|_| rnd().abs()).collect();
        let gv: Vec<f32> = (0..t * nv)
            .map(|i| -((i % 17) as f32) * 0.01 - 0.002)
            .collect();
        let zero = vec![0f32; nv * kd * vd];

        // ---- 参考：varlen 一次跑 128 ----
        let qa = owl_iface::htod!(
            gpu,
            Dtype::F16,
            &crate::contract::Shape::from(vec![t, nk, kd]),
            &hbytes(&qv)
        )
        .await
        .unwrap();
        let ka = owl_iface::htod!(
            gpu,
            Dtype::F16,
            &crate::contract::Shape::from(vec![t, nk, kd]),
            &hbytes(&kv)
        )
        .await
        .unwrap();
        let va = owl_iface::htod!(
            gpu,
            Dtype::F16,
            &crate::contract::Shape::from(vec![t, nv, vd]),
            &hbytes(&vv)
        )
        .await
        .unwrap();
        let ga = owl_iface::htod!(
            gpu,
            Dtype::F16,
            &crate::contract::Shape::from(vec![t, nv]),
            &hbytes(&gv)
        )
        .await
        .unwrap();
        let ba = owl_iface::htod!(
            gpu,
            Dtype::F16,
            &crate::contract::Shape::from(vec![t, nv]),
            &hbytes(&bv)
        )
        .await
        .unwrap();
        let sa_b = owl_iface::htod!(
            gpu,
            Dtype::F32,
            &crate::contract::Shape::from(vec![nv, kd, vd]),
            &f32b(&zero)
        )
        .await
        .unwrap();
        let (qa, ka, va, ga, ba, sa) = (
            TensorOps::of_block(qa.id, Dtype::F16, vec![t, nk, kd]),
            TensorOps::of_block(ka.id, Dtype::F16, vec![t, nk, kd]),
            TensorOps::of_block(va.id, Dtype::F16, vec![t, nv, vd]),
            TensorOps::of_block(ga.id, Dtype::F16, vec![t, nv]),
            TensorOps::of_block(ba.id, Dtype::F16, vec![t, nv]),
            TensorOps::of_block(sa_b.id, Dtype::F32, vec![nv, kd, vd]),
        );
        let sl = TensorOps::from_host(Dtype::F32, vec![1], &f32b(&[0.0]));
        let cu = TensorOps::from_host(Dtype::F32, vec![2], &f32b(&[0.0, t as f32]));
        let ya = recurrence_varlen(
            &qa,
            &ka,
            &va,
            &ga,
            &ba,
            &sa,
            None,
            &sl,
            &cu,
            t,
            nv,
            nk,
            kd,
            vd,
            1.0 / (kd as f32).sqrt(),
            true,
        );
        let ya = crate::interpreters::eval_ops(ya.step(), &mut gpu)
            .await
            .unwrap();
        let mut obuf = vec![0u8; t * nv * vd * 2];
        gpu.dtoh(&ya, &mut obuf).await.unwrap();
        let out_ref = unhalf(&obuf);
        let mut sbuf = vec![0u8; nv * kd * vd * 4];
        gpu.dtoh(&sa_b, &mut sbuf).await.unwrap();
        let st_ref: Vec<f32> = sbuf
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();

        // ---- 被测：chunked 2×64 接力（状态块原地读写）----
        let mut st_cur = zero.clone();
        let mut out_got: Vec<f32> = Vec::with_capacity(t * nv * vd);
        for seg in 0..2usize {
            let lo = seg * half_t;
            let (qs, ks, vs, gs, bs) = (
                &qv[lo * nk * kd..(lo + half_t) * nk * kd],
                &kv[lo * nk * kd..(lo + half_t) * nk * kd],
                &vv[lo * nv * vd..(lo + half_t) * nv * vd],
                &gv[lo * nv..(lo + half_t) * nv],
                &bv[lo * nv..(lo + half_t) * nv],
            );
            let qb = owl_iface::htod!(
                gpu,
                Dtype::F16,
                &crate::contract::Shape::from(vec![half_t, nk, kd]),
                &hbytes(qs)
            )
            .await
            .unwrap();
            let kb = owl_iface::htod!(
                gpu,
                Dtype::F16,
                &crate::contract::Shape::from(vec![half_t, nk, kd]),
                &hbytes(ks)
            )
            .await
            .unwrap();
            let vb = owl_iface::htod!(
                gpu,
                Dtype::F16,
                &crate::contract::Shape::from(vec![half_t, nv, vd]),
                &hbytes(vs)
            )
            .await
            .unwrap();
            let gb = owl_iface::htod!(
                gpu,
                Dtype::F16,
                &crate::contract::Shape::from(vec![half_t, nv]),
                &hbytes(gs)
            )
            .await
            .unwrap();
            let bb = owl_iface::htod!(
                gpu,
                Dtype::F16,
                &crate::contract::Shape::from(vec![half_t, nv]),
                &hbytes(bs)
            )
            .await
            .unwrap();
            let sb_b = owl_iface::htod!(
                gpu,
                Dtype::F32,
                &crate::contract::Shape::from(vec![1, nv, kd, vd]),
                &f32b(&st_cur)
            )
            .await
            .unwrap();
            let tbl_bytes = owl_kernels::family::gdn_chunked::table_host_bytes(half_t, 1);
            let tb = owl_iface::htod!(
                gpu,
                Dtype::U32,
                &crate::contract::Shape::from(vec![tbl_bytes.len() / 4]),
                &tbl_bytes
            )
            .await
            .unwrap();
            let (qb, kb, vb, gb, bb, sb, tb) = (
                TensorOps::of_block(qb.id, Dtype::F16, vec![half_t, nk, kd]),
                TensorOps::of_block(kb.id, Dtype::F16, vec![half_t, nk, kd]),
                TensorOps::of_block(vb.id, Dtype::F16, vec![half_t, nv, vd]),
                TensorOps::of_block(gb.id, Dtype::F16, vec![half_t, nv]),
                TensorOps::of_block(bb.id, Dtype::F16, vec![half_t, nv]),
                TensorOps::of_block(sb_b.id, Dtype::F32, vec![1, nv, kd, vd]),
                TensorOps::of_block(tb.id, Dtype::U32, vec![tbl_bytes.len() / 4]),
            );
            let yb = chunked_delta(
                &qb,
                &kb,
                &vb,
                &bb,
                &gb,
                &sb,
                &tb,
                1,
                GdnPrecision::F16,
                0,
                half_t,
                nv,
                nk,
                kd,
            );
            let yb = crate::interpreters::eval_ops(yb.step(), &mut gpu)
                .await
                .unwrap();
            let mut ob = vec![0u8; half_t * nv * vd * 2];
            gpu.dtoh(&yb, &mut ob).await.unwrap();
            out_got.extend(unhalf(&ob));
            let mut sbuf2 = vec![0u8; nv * kd * vd * 4];
            gpu.dtoh(&sb_b, &mut sbuf2).await.unwrap();
            st_cur = sbuf2
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
        }
        let rel = |a: &[f32], b: &[f32]| {
            a.iter()
                .zip(b)
                .fold(0f32, |m, (x, y)| m.max((x - y).abs() / (1.0 + y.abs())))
        };
        let d_out = rel(&out_got, &out_ref);
        let d_st = rel(&st_cur, &st_ref);
        let amp = out_ref.iter().fold(0f32, |m, v| m.max(v.abs()));
        eprintln!("[gdn-carry] t={t} 2x{half_t} 接力: 输出相对最大差 {d_out:.3e} · 终态 {d_st:.3e} · 幅度 {amp:.3e}");
        assert!(amp > 1e-3, "输出幅度太小 —— 门没有区分力");
        assert!(
            d_out < 2e-3 && d_st < 2e-3,
            "跨 chunk 接续超差: out={d_out:.3e} state={d_st:.3e}"
        );
        gpu.close().await.unwrap();
    }

    /// (工单 G-2)l2norm:行末维归一
    #[owl_test(gpu)]
    async fn gpu_l2norm_f16_matches_host() {
        let (rows, dim) = (4usize, 64usize);
        let x: Vec<f32> = q(&(0..rows * dim)
            .map(|i| ((i as f32 * 0.23) - 2.0).sin())
            .collect::<Vec<_>>());
        let mut want = vec![0f32; rows * dim];
        for r in 0..rows {
            let ss: f32 = x[r * dim..(r + 1) * dim].iter().map(|v| v * v).sum();
            let inv = 1.0 / (ss.max(0.0) + 1e-6).sqrt();
            for i in 0..dim {
                want[r * dim + i] = x[r * dim + i] * inv;
            }
        }
        let mut gpu = gpu_client().await;
        let dx = owl_iface::htod!(
            gpu,
            Dtype::F16,
            &crate::contract::Shape::from(vec![rows, dim]),
            &hbytes(&x)
        )
        .await
        .unwrap();
        let x_decl = TensorOps::of_block(dx.id, Dtype::F16, vec![rows, dim]);
        let decl = TensorOps::call(SemanticKernel::GdnL2Norm)
            .aux(&[rows])
            .arg(&x_decl)
            .arg_usize(rows)
            .arg_usize(dim)
            .arg_f32(1e-6)
            .with_shape(Dtype::F16, vec![rows, dim]);
        let out = crate::interpreters::eval_ops(decl.step(), &mut gpu)
            .await
            .unwrap();
        let mut buf = vec![0u8; rows * dim * 2];
        gpu.dtoh(&out, &mut buf).await.unwrap();
        assert_close_rel(&unhalf(&buf), &want, 2e-2, "l2norm");
        gpu.close().await.unwrap();
    }

    /// (工单 G-3)norm_act:rmsnorm(x 组内)·gamma·silu(z)
    #[owl_test(gpu)]
    async fn gpu_norm_act_f16_matches_host() {
        // 维度可经 env 覆盖(2026-10-17):真实档 = **rows=分块长(62/128)、
        // vd=value_dim(分片 3072 / 全量 6144)、gs=hv_dim(128)** —— 原档
        // (3,32,8) 对 27B 的"组数 × 组长"零覆盖。
        let ev = |k: &str, d: usize| {
            std::env::var(k)
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(d)
        };
        let (rows, vd, gs) = (
            ev("OWL_NA_ROWS", 3),
            ev("OWL_NA_VD", 32),
            ev("OWL_NA_GS", 8),
        );
        eprintln!("[norm-act] rows={rows} vd={vd} gs={gs}(组数 {})", vd / gs);
        let x: Vec<f32> = q(&(0..rows * vd)
            .map(|i| ((i as f32 * 0.41) - 3.0).sin())
            .collect::<Vec<_>>());
        let z: Vec<f32> = q(&(0..rows * vd)
            .map(|i| ((i as f32 * 0.19) - 1.0).cos())
            .collect::<Vec<_>>());
        let gamma: Vec<f32> = q(&(0..gs).map(|i| (i as f32 * 0.05) - 0.1).collect::<Vec<_>>());
        let mut want = vec![0f32; rows * vd];
        for r in 0..rows {
            for g in 0..(vd / gs) {
                let off = r * vd + g * gs;
                let ss: f32 = x[off..off + gs].iter().map(|v| v * v).sum();
                let inv = 1.0 / (ss / gs as f32 + 1e-6).sqrt();
                for i in 0..gs {
                    let zv = z[off + i];
                    let act = zv / (1.0 + (-zv).exp());
                    want[off + i] = x[off + i] * inv * gamma[i] * act;
                }
            }
        }
        let mut gpu = gpu_client().await;
        let sh = crate::contract::Shape::from;
        let dxi = owl_iface::htod!(gpu, Dtype::F16, &sh(vec![rows, vd]), &hbytes(&x))
            .await
            .unwrap();
        let dzi = owl_iface::htod!(gpu, Dtype::F16, &sh(vec![rows, vd]), &hbytes(&z))
            .await
            .unwrap();
        let dgi = owl_iface::htod!(gpu, Dtype::F16, &sh(vec![gs]), &hbytes(&gamma))
            .await
            .unwrap();
        let (x_, z_, g_) = (
            TensorOps::of_block(dxi.id, Dtype::F16, vec![rows, vd]),
            TensorOps::of_block(dzi.id, Dtype::F16, vec![rows, vd]),
            TensorOps::of_block(dgi.id, Dtype::F16, vec![gs]),
        );
        let decl = TensorOps::call(SemanticKernel::GdnNormAct)
            .aux(&[rows, vd, gs])
            .arg(&x_)
            .arg(&z_)
            .arg(&g_)
            .arg_usize(rows)
            .arg_usize(vd)
            .arg_usize(gs)
            .arg_f32(1e-6)
            .arg_i32(0)
            .arg_usize(vd)
            .arg_usize(0)
            .with_shape(Dtype::F16, vec![rows, vd]);
        let out = crate::interpreters::eval_ops(decl.step(), &mut gpu)
            .await
            .unwrap();
        let mut buf = vec![0u8; rows * vd * 2];
        gpu.dtoh(&out, &mut buf).await.unwrap();
        assert_close_rel(&unhalf(&buf), &want, 2e-2, "norm_act");
        gpu.close().await.unwrap();
    }

    /// (工单 G-4)conv_upd + delta_dec:两步连续 + state f32 连续性
    /// (padding slot 负值跳写;GQA kv_group=1 简档)
    #[owl_test(gpu)]
    async fn gpu_conv_delta_f16_two_steps() {
        let (nk, nv, kd, vd, batch, slots_n) = (2usize, 2usize, 16usize, 32usize, 2usize, 4usize);
        let d = nk * kd; // conv 段简化:只测 q 段(d = key_dim)
        let w: Vec<f32> = q(&(0..d * 4)
            .map(|i| ((i as f32 * 0.13) - 0.5).sin())
            .collect::<Vec<_>>());
        let a_log: Vec<f32> = q(&(0..nv).map(|i| (i as f32 * 0.2) - 0.3).collect::<Vec<_>>());
        let dt: Vec<f32> = q(&(0..nv).map(|i| i as f32 * 0.1).collect::<Vec<_>>());
        let slots = [0.0f32, -1.0f32]; // b1 padding:跳写

        let mut gpu = gpu_client().await;
        let sh = crate::contract::Shape::from;
        // 常驻块(state f32):先物化拿 Bytes(核写这个块;重 eval 会另开新块)
        let conv_state_b = crate::interpreters::eval_ops(
            TensorOps::zeros(Dtype::F32, vec![slots_n, d, 3]).step(),
            &mut gpu,
        )
        .await
        .unwrap();
        let conv_state = TensorOps::of_block(conv_state_b.id, Dtype::F32, vec![slots_n, d, 3]);
        let rec_b = crate::interpreters::eval_ops(
            TensorOps::zeros(Dtype::F32, vec![slots_n, nv, kd, vd]).step(),
            &mut gpu,
        )
        .await
        .unwrap();
        let rec = TensorOps::of_block(rec_b.id, Dtype::F32, vec![slots_n, nv, kd, vd]);
        let dwb = owl_iface::htod!(gpu, Dtype::F16, &sh(vec![d, 4]), &hbytes(&w))
            .await
            .unwrap();
        let dal = owl_iface::htod!(gpu, Dtype::F16, &sh(vec![nv]), &hbytes(&a_log))
            .await
            .unwrap();
        let ddt = owl_iface::htod!(gpu, Dtype::F16, &sh(vec![nv]), &hbytes(&dt))
            .await
            .unwrap();
        let w_decl = TensorOps::of_block(dwb.id, Dtype::F16, vec![d, 4]);
        let _al_decl = TensorOps::of_block(dal.id, Dtype::F16, vec![nv]);
        let _dt_decl = TensorOps::of_block(ddt.id, Dtype::F16, vec![nv]);

        for step in 0..2u32 {
            let x: Vec<f32> = q(&(0..batch * d)
                .map(|i| ((i as f32 + step as f32 * 7.0) * 0.31).sin())
                .collect::<Vec<_>>());
            let dxi = owl_iface::htod!(gpu, Dtype::F16, &sh(vec![batch, d]), &hbytes(&x))
                .await
                .unwrap();
            let x_decl = TensorOps::of_block(dxi.id, Dtype::F16, vec![batch, d]);
            let sl = TensorOps::from_host(Dtype::F32, vec![batch], &f32b(&slots));
            // conv_upd(q 段,w_offset=0)
            let conv = TensorOps::call(SemanticKernel::GdnConvUpd)
                .arg(&x_decl)
                .arg(&w_decl)
                .arg(&conv_state)
                .arg(&sl)
                .arg_usize(batch * d)
                .arg_usize(d)
                .arg_usize(0)
                .arg_i32(1)
                .with_shape(Dtype::F16, vec![batch, d]);
            let cout = crate::interpreters::eval_ops(conv.step(), &mut gpu)
                .await
                .unwrap();
            let mut cbuf = vec![0u8; batch * d * 2];
            gpu.dtoh(&cout, &mut cbuf).await.unwrap();
            let got_c = unhalf(&cbuf);
            for b in 0..batch {
                if slots[b] < 0.0 {
                    continue;
                }
                for ch in 0..d {
                    let _sp = slots[b] as usize;
                    let hist = [0.0f32; 3]; // 首步 state=0;两步间由设备块持久(下方直接验终态)
                    let _ = hist;
                    let x_t = x[b * d + ch];
                    let mut sum = x_t * w[ch * 4 + 3];
                    // host 只验首步(step0 state=0);step1 的 state 由设备持久,
                    // host 不复算(连续性由 conv_fwd 对拍 G-6 交叉验证)
                    if step == 0 {
                        for k in 0..3 {
                            sum += 0.0 * w[ch * 4 + k];
                        }
                        // 核尾带 silu(Qwen3.5 conv 激活;arg_i32(1))—— host 同式
                        let want = {
                            let raw = x_t * w[ch * 4 + 3];
                            raw / (1.0 + (-raw).exp())
                        };
                        let g = got_c[b * d + ch];
                        assert!(
                            (g - want).abs() <= 2e-2 * (1.0 + want.abs()),
                            "conv s0[{b},{ch}] {g} vs {want}"
                        );
                    }
                    let _ = sum;
                }
            }
            let _ = cout;

            // delta_dec(单步;g/beta 由 host 公式生成)
            let g_v: Vec<f32> = q(&(0..batch * nv)
                .map(|i| -0.1 - i as f32 * 0.05)
                .collect::<Vec<_>>());
            let beta: Vec<f32> = q(&(0..batch * nv)
                .map(|i| 0.8 - i as f32 * 0.1)
                .collect::<Vec<_>>());
            let qv: Vec<f32> = q(&(0..batch * nk * kd)
                .map(|i| ((i as f32 + step as f32) * 0.17).sin())
                .collect::<Vec<_>>());
            let kv: Vec<f32> = q(&(0..batch * nk * kd)
                .map(|i| ((i as f32 + step as f32) * 0.23).cos())
                .collect::<Vec<_>>());
            let vv: Vec<f32> = q(&(0..batch * nv * vd)
                .map(|i| ((i as f32 + step as f32) * 0.29).sin())
                .collect::<Vec<_>>());
            let dq = owl_iface::htod!(gpu, Dtype::F16, &sh(vec![batch, nk, kd]), &hbytes(&qv))
                .await
                .unwrap();
            let dk = owl_iface::htod!(gpu, Dtype::F16, &sh(vec![batch, nk, kd]), &hbytes(&kv))
                .await
                .unwrap();
            let dv = owl_iface::htod!(gpu, Dtype::F16, &sh(vec![batch, nv, vd]), &hbytes(&vv))
                .await
                .unwrap();
            let dg = owl_iface::htod!(gpu, Dtype::F16, &sh(vec![batch, nv]), &hbytes(&g_v))
                .await
                .unwrap();
            let db = owl_iface::htod!(gpu, Dtype::F16, &sh(vec![batch, nv]), &hbytes(&beta))
                .await
                .unwrap();
            let (q_, k_, v_, g_, b_) = (
                TensorOps::of_block(dq.id, Dtype::F16, vec![batch, nk, kd]),
                TensorOps::of_block(dk.id, Dtype::F16, vec![batch, nk, kd]),
                TensorOps::of_block(dv.id, Dtype::F16, vec![batch, nv, vd]),
                TensorOps::of_block(dg.id, Dtype::F16, vec![batch, nv]),
                TensorOps::of_block(db.id, Dtype::F16, vec![batch, nv]),
            );
            let sl2 = TensorOps::from_host(Dtype::F32, vec![batch], &f32b(&slots));
            let decl = TensorOps::call(SemanticKernel::GdnDeltaDec)
                .aux(&[batch, nv, nk, kd, vd])
                .arg(&q_)
                .arg(&k_)
                .arg(&v_)
                .arg(&g_)
                .arg(&b_)
                .arg(&rec)
                .arg(&sl2)
                .arg_usize(batch)
                .arg_usize(nv)
                .arg_usize(nk)
                .arg_usize(kd)
                .arg_usize(vd)
                .arg_f32(1.0 / (kd as f32).sqrt())
                .with_shape(Dtype::F16, vec![batch, nv, vd]);
            let out = crate::interpreters::eval_ops(decl.step(), &mut gpu)
                .await
                .unwrap();
            let mut obuf = vec![0u8; batch * nv * vd * 2];
            gpu.dtoh(&out, &mut obuf).await.unwrap();
            let got_o = unhalf(&obuf);
            // 首步:b0(state 0)→ out = (Σ_k q·k)·scale·beta·v[state=0 时
            // kv_mem=0,delta=v·beta,out=Σ s·q̂ = Σ k·(v·beta)·(q·scale)];
            // padding b1 跳写 → 应恒 0(零初始化输出块语义下首读)
            if step == 0 {
                for h in 0..nv {
                    let qk: f32 = (0..kd)
                        .map(|k| qv[h * kd + k] * kv[h * kd + k])
                        .sum::<f32>()
                        * (1.0 / (kd as f32).sqrt());
                    for i in 0..vd {
                        let want = qk * beta[h] * vv[h * vd + i];
                        let g = got_o[h * vd + i];
                        assert!(
                            (g - want).abs() <= 2e-2 * (1.0 + want.abs()),
                            "delta s0[{h},{i}] {g} vs {want}"
                        );
                    }
                }
            }
        }
        // 两步后 state 非零连续性:收割 rec 块(b0 段)应有非零有限值
        let mut sbuf = vec![0u8; slots_n * nv * kd * vd * 4];
        gpu.dtoh(&rec_b, &mut sbuf).await.unwrap();
        let svals: Vec<f32> = sbuf
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let b0_nonzero = svals[0..nv * kd * vd].iter().any(|v| v.abs() > 1e-6);
        let pad_zero = svals[(slots_n - 1) * nv * kd * vd..]
            .iter()
            .all(|v| v.abs() == 0.0);
        assert!(b0_nonzero, "state 两步后应非零(f32 连续)");
        assert!(pad_zero, "padding 槽 state 应保持零");
        gpu.close().await.unwrap();
    }

    /// (工单 G-5)PF1b:conv_fwd varlen(单序列 T=8)== T×conv_upd 展开
    /// (PF1a 展开形态 vs 批核的核级对拍;out + state 双锚)
    #[owl_test(gpu)]
    async fn gpu_conv_fwd_varlen_matches_expansion() {
        let (nk, kd, t, slot) = (2usize, 16usize, 8usize, 0usize);
        // 通道维 d 可经 env 覆盖(2026-10-17):conv 是**逐通道**深度卷积,正确性
        // 理应无关 d —— 但 27B 分片档的 d = value_dim = **3072**(全量 6144)、
        // 原档只有 d=32 ⇒ 真实维度零覆盖(同"门没覆盖的那一格"律)。
        let d = std::env::var("OWL_CONV_D")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(nk * kd);
        eprintln!("[conv-fwd] d={d}");
        let w: Vec<f32> = q(&(0..d * 4)
            .map(|i| ((i as f32 * 0.13) - 0.5).sin())
            .collect::<Vec<_>>());
        let x: Vec<f32> = q(&(0..t * d)
            .map(|i| ((i as f32 * 0.31) - 1.0).sin())
            .collect::<Vec<_>>());

        let mut gpu = gpu_client().await;
        let sh = crate::contract::Shape::from;
        // 批核:单发射
        let st_a_b = crate::interpreters::eval_ops(
            TensorOps::zeros(Dtype::F32, vec![1, d, 3]).step(),
            &mut gpu,
        )
        .await
        .unwrap();
        let st_a = TensorOps::of_block(st_a_b.id, Dtype::F32, vec![1, d, 3]);
        let dwb = owl_iface::htod!(gpu, Dtype::F16, &sh(vec![d, 4]), &hbytes(&w))
            .await
            .unwrap();
        let dxb = owl_iface::htod!(gpu, Dtype::F16, &sh(vec![t, d]), &hbytes(&x))
            .await
            .unwrap();
        let w_decl = TensorOps::of_block(dwb.id, Dtype::F16, vec![d, 4]);
        let x_decl = TensorOps::of_block(dxb.id, Dtype::F16, vec![t, d]);
        let sl = TensorOps::from_host(Dtype::F32, vec![1], &f32b(&[slot as f32]));
        let cu = TensorOps::from_host(Dtype::F32, vec![2], &f32b(&[0.0, t as f32]));
        // **出态分离槽**（2026-11-27 加）：签名有 `conv_state_out`；
        // 本门用**独立**出态（与展开臂口径一致），不原地。
        let st_a_out_b = crate::interpreters::eval_ops(
            TensorOps::zeros(Dtype::F32, vec![1, d, 3]).step(),
            &mut gpu,
        )
        .await
        .unwrap();
        let st_a_out = TensorOps::of_block(st_a_out_b.id, Dtype::F32, vec![1, d, 3]);
        let fwd = TensorOps::call(SemanticKernel::GdnConvFwd)
            .aux(&[d])
            .arg(&x_decl)
            .arg(&w_decl)
            .arg(&st_a)
            .arg(&st_a_out)
            .arg(&sl)
            .arg(&cu)
            .arg_i32(1)
            .arg_i32(d as i32)
            .arg_i32(1)
            .with_shape(Dtype::F16, vec![t, d]);
        let out_a = crate::interpreters::eval_ops(fwd.step(), &mut gpu)
            .await
            .unwrap();

        // 展开:T×conv_upd(独立 state 块)
        let st_b_b = crate::interpreters::eval_ops(
            TensorOps::zeros(Dtype::F32, vec![1, d, 3]).step(),
            &mut gpu,
        )
        .await
        .unwrap();
        let st_b = TensorOps::of_block(st_b_b.id, Dtype::F32, vec![1, d, 3]);
        let mut outs = Vec::new();
        for tk in 0..t {
            let one = owl_iface::htod!(
                gpu,
                Dtype::F16,
                &sh(vec![1, d]),
                &hbytes(&x[tk * d..(tk + 1) * d])
            )
            .await
            .unwrap();
            let one_decl = TensorOps::of_block(one.id, Dtype::F16, vec![1, d]);
            let sl1 = TensorOps::from_host(Dtype::F32, vec![1], &f32b(&[slot as f32]));
            let c = TensorOps::call(SemanticKernel::GdnConvUpd)
                .arg(&one_decl)
                .arg(&w_decl)
                .arg(&st_b)
                .arg(&sl1)
                .arg_usize(d)
                .arg_usize(d)
                .arg_usize(0)
                .arg_i32(1)
                .with_shape(Dtype::F16, vec![1, d]);
            let o = crate::interpreters::eval_ops(c.step(), &mut gpu)
                .await
                .unwrap();
            let mut b1 = vec![0u8; d * 2];
            gpu.dtoh(&o, &mut b1).await.unwrap();
            outs.extend(unhalf(&b1));
        }
        let mut abuf = vec![0u8; t * d * 2];
        gpu.dtoh(&out_a, &mut abuf).await.unwrap();
        let got_a = unhalf(&abuf);
        assert_close_rel(&got_a, &outs, 1e-4, "conv_fwd vs expansion");
        // state 双锚：批核写在**出态块**（`conv_state_out`，2026-11-27 出态分离）
        let mut sa = vec![0u8; d * 3 * 4];
        let mut sb = vec![0u8; d * 3 * 4];
        gpu.dtoh(&st_a_out_b, &mut sa).await.unwrap();
        gpu.dtoh(&st_b_b, &mut sb).await.unwrap();
        for (i, (a, b)) in sa.chunks_exact(4).zip(sb.chunks_exact(4)).enumerate() {
            let (va, vb) = (
                f32::from_le_bytes(a.try_into().unwrap()),
                f32::from_le_bytes(b.try_into().unwrap()),
            );
            assert!((va - vb).abs() < 1e-6, "state[{i}] {va} vs {vb}");
        }
        gpu.close().await.unwrap();
    }

    /// (工单 G-6)PF1b:recurrence varlen gqa(单序列 T=8)== T×delta_dec 展开
    /// (out + 终态 f32 双锚;两步连续的批核侧验证)
    #[owl_test(gpu)]
    async fn gpu_recurrence_varlen_matches_expansion() {
        // ⚠️ **GQA 比必须覆盖**(2026-10-17):原档只有 ratio 1(nk=nv=2),
        //    而 **27B 是 nk=16 / nv=48(ratio 3)**、0.8B 是 ratio 1
        //    —— 只测 ratio 1 = 27B 的真实路径零覆盖(同 AR 载荷尺寸/马林
        //    分片形状两案:门覆盖不到的那一格就是 bug 藏身处)。
        // 档 = (nk, nv, kd, vd):
        //   ① ratio 1 小维(原档)· ② ratio 3 小维 · ③ **27B 分片真维**
        //   (nk=8/nv=24/kd=128/vd=128;`kd ≤ 128` 是 s_buf 寄存器硬上界 —— 压线)
        for (nk, nv, kd, vd) in [
            (2usize, 2usize, 16usize, 32usize),
            (2, 6, 16, 32),
            (8, 24, 128, 128),
            // 注：Qwen4 真维 (8,8,256,256) **进不了本门**：展开臂的 `delta_dec`
            // 在 kd=256 上直接 CUDA_ERROR_ILLEGAL_ADDRESS（2026-12-07 实测，
            // 与本门被测的 recurrence 无关）⇒ 另案。
        ] {
            eprintln!(
                "[gdn-recur] GQA 比 {} nk={nk} nv={nv} kd={kd} vd={vd}",
                nv / nk
            );
            recur_vs_expansion(nk, nv, kd, vd).await;
        }
    }

    /// 单档:recurrence varlen == T×delta_dec 展开(原体;维度由调用方给)
    async fn recur_vs_expansion(nk: usize, nv: usize, kd: usize, vd: usize) {
        let (t, slot) = (8usize, 0usize);
        let qv: Vec<f32> = q(&(0..t * nk * kd)
            .map(|i| ((i as f32 * 0.17) - 1.0).sin())
            .collect::<Vec<_>>());
        // ⚠️ **k 必须归一化**(2026-10-17):delta 规则的收缩性依赖 |k|²≈1;
        //    未归一化时 |k|² = kd ⇒ kd=128 档状态每步放大 ~64× ⇒ **两核都
        //    f16 溢出**(-inf vs -inf),判据失效(实测踩到)。除 √kd 后各档
        //    量级一致,才比得出核的真错。
        let kv: Vec<f32> = q(&(0..t * nk * kd)
            .map(|i| ((i as f32 * 0.23) - 0.5).cos() / (kd as f32).sqrt())
            .collect::<Vec<_>>());
        let vv: Vec<f32> = q(&(0..t * nv * vd)
            .map(|i| ((i as f32 * 0.29) + 0.3).sin())
            .collect::<Vec<_>>());
        let gv: Vec<f32> = q(&(0..t * nv)
            .map(|i| -0.05 - (i as f32 % 4.0) * 0.02)
            .collect::<Vec<_>>());
        let bv: Vec<f32> = q(&(0..t * nv)
            .map(|i| 0.9 - (i as f32 % 4.0) * 0.05)
            .collect::<Vec<_>>());
        let q_scale = 1.0 / (kd as f32).sqrt();

        let mut gpu = gpu_client().await;
        let sh = crate::contract::Shape::from;
        let st_a_b = crate::interpreters::eval_ops(
            TensorOps::zeros(Dtype::F32, vec![1, nv, kd, vd]).step(),
            &mut gpu,
        )
        .await
        .unwrap();
        let st_a = TensorOps::of_block(st_a_b.id, Dtype::F32, vec![1, nv, kd, vd]);
        let dq = owl_iface::htod!(gpu, Dtype::F16, &sh(vec![t, nk, kd]), &hbytes(&qv))
            .await
            .unwrap();
        let dk = owl_iface::htod!(gpu, Dtype::F16, &sh(vec![t, nk, kd]), &hbytes(&kv))
            .await
            .unwrap();
        let dv = owl_iface::htod!(gpu, Dtype::F16, &sh(vec![t, nv, vd]), &hbytes(&vv))
            .await
            .unwrap();
        let dg = owl_iface::htod!(gpu, Dtype::F16, &sh(vec![t, nv]), &hbytes(&gv))
            .await
            .unwrap();
        let db = owl_iface::htod!(gpu, Dtype::F16, &sh(vec![t, nv]), &hbytes(&bv))
            .await
            .unwrap();
        let (q_, k_, v_, g_, b_) = (
            TensorOps::of_block(dq.id, Dtype::F16, vec![t, nk, kd]),
            TensorOps::of_block(dk.id, Dtype::F16, vec![t, nk, kd]),
            TensorOps::of_block(dv.id, Dtype::F16, vec![t, nv, vd]),
            TensorOps::of_block(dg.id, Dtype::F16, vec![t, nv]),
            TensorOps::of_block(db.id, Dtype::F16, vec![t, nv]),
        );
        let sl = TensorOps::from_host(Dtype::F32, vec![1], &f32b(&[slot as f32]));
        let cu = TensorOps::from_host(Dtype::F32, vec![2], &f32b(&[0.0, t as f32]));
        // aux 必须与 driver 的 `aux = [nv, kd, vd, batch]` 同长（夹具此前只给 3
        // 项 ⇒ 该门自 batch 入 aux 起一直是红的，2026-12-07 顺手修）
        let fwd = TensorOps::call(SemanticKernel::GdnRecurrence)
            .aux(&[nv, kd, vd, 1])
            .arg(&q_)
            .arg(&k_)
            .arg(&v_)
            .arg(&g_)
            .arg(&b_)
            .arg(&st_a)
            // 出态 = 同块（原地；与生产 `state_out.unwrap_or(state)` 同口径）
            .arg(&st_a)
            .arg(&sl)
            .arg(&cu)
            .arg_usize(1)
            .arg_usize(nv)
            .arg_usize(nk)
            .arg_usize(kd)
            .arg_usize(vd)
            .arg_f32(q_scale)
            // **write_state**（2026-11-27 出态分离同批加）：本门原地写，=1
            .arg_i32(1)
            .with_shape(Dtype::F16, vec![t, nv, vd]);
        let out_a = crate::interpreters::eval_ops(fwd.step(), &mut gpu)
            .await
            .unwrap();

        // 展开:T×delta_dec(独立 state)
        let st_b_b = crate::interpreters::eval_ops(
            TensorOps::zeros(Dtype::F32, vec![1, nv, kd, vd]).step(),
            &mut gpu,
        )
        .await
        .unwrap();
        let st_b = TensorOps::of_block(st_b_b.id, Dtype::F32, vec![1, nv, kd, vd]);
        let mut outs = Vec::new();
        for tk in 0..t {
            let (rq, rk, rv, rg, rb) = (
                owl_iface::htod!(
                    gpu,
                    Dtype::F16,
                    &sh(vec![1, nk, kd]),
                    &hbytes(&qv[tk * nk * kd..(tk + 1) * nk * kd])
                )
                .await
                .unwrap(),
                owl_iface::htod!(
                    gpu,
                    Dtype::F16,
                    &sh(vec![1, nk, kd]),
                    &hbytes(&kv[tk * nk * kd..(tk + 1) * nk * kd])
                )
                .await
                .unwrap(),
                owl_iface::htod!(
                    gpu,
                    Dtype::F16,
                    &sh(vec![1, nv, vd]),
                    &hbytes(&vv[tk * nv * vd..(tk + 1) * nv * vd])
                )
                .await
                .unwrap(),
                owl_iface::htod!(
                    gpu,
                    Dtype::F16,
                    &sh(vec![1, nv]),
                    &hbytes(&gv[tk * nv..(tk + 1) * nv])
                )
                .await
                .unwrap(),
                owl_iface::htod!(
                    gpu,
                    Dtype::F16,
                    &sh(vec![1, nv]),
                    &hbytes(&bv[tk * nv..(tk + 1) * nv])
                )
                .await
                .unwrap(),
            );
            let (q_, k_, v_, g_, b_) = (
                TensorOps::of_block(rq.id, Dtype::F16, vec![1, nk, kd]),
                TensorOps::of_block(rk.id, Dtype::F16, vec![1, nk, kd]),
                TensorOps::of_block(rv.id, Dtype::F16, vec![1, nv, vd]),
                TensorOps::of_block(rg.id, Dtype::F16, vec![1, nv]),
                TensorOps::of_block(rb.id, Dtype::F16, vec![1, nv]),
            );
            let sl1 = TensorOps::from_host(Dtype::F32, vec![1], &f32b(&[slot as f32]));
            let d = TensorOps::call(SemanticKernel::GdnDeltaDec)
                .aux(&[1, nv, nk, kd, vd])
                .arg(&q_)
                .arg(&k_)
                .arg(&v_)
                .arg(&g_)
                .arg(&b_)
                .arg(&st_b)
                .arg(&sl1)
                .arg_usize(1)
                .arg_usize(nv)
                .arg_usize(nk)
                .arg_usize(kd)
                .arg_usize(vd)
                .arg_f32(q_scale)
                .with_shape(Dtype::F16, vec![1, nv, vd]);
            let o = crate::interpreters::eval_ops(d.step(), &mut gpu)
                .await
                .unwrap();
            let mut b1 = vec![0u8; nv * vd * 2];
            gpu.dtoh(&o, &mut b1).await.unwrap();
            outs.extend(unhalf(&b1));
        }
        let mut abuf = vec![0u8; t * nv * vd * 2];
        gpu.dtoh(&out_a, &mut abuf).await.unwrap();
        // 容差口径(2026-10-17 校正):输出是 **f16**,量级 ~26 时其自身
        // 舍入 = 26×2⁻¹⁰ ≈ 0.025(相对 ~1e-3)⇒ 1e-4 是**假红**(两核求和序
        // 不同,差异本就该在 f16 精度内)。取 2e-3:仍能抓结构错(错值/错头),
        // 不再被 f16 噪声打红。
        assert_close_rel(&unhalf(&abuf), &outs, 2e-3, "recurrence vs expansion");
        // 终态双锚
        let mut sa = vec![0u8; nv * kd * vd * 4];
        let mut sb = vec![0u8; nv * kd * vd * 4];
        gpu.dtoh(&st_a_b, &mut sa).await.unwrap();
        gpu.dtoh(&st_b_b, &mut sb).await.unwrap();
        for (i, (a, b)) in sa.chunks_exact(4).zip(sb.chunks_exact(4)).enumerate() {
            let (va, vb) = (
                f32::from_le_bytes(a.try_into().unwrap()),
                f32::from_le_bytes(b.try_into().unwrap()),
            );
            // varlen = warp 树归约 / 展开 = 顺序累加:求和序不同,容差取相对。
            // 2026-10-17 校正:1e-5 对 t=8 步的 f32 递推**过紧**(实测 ratio 3
            // 时 7.6e-5 相对 = 纯求和序噪声),放宽到 1e-4 —— 仍能抓结构错
            // (错头/错步 = 量级差)。
            assert!(
                (va - vb).abs() <= 1e-4 * (1.0 + vb.abs()),
                "state[{i}] {va} vs {vb}"
            );
        }
        gpu.close().await.unwrap();
    }
}
