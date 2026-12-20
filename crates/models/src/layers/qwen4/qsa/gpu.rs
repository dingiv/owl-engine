//! Qwen4 QSA 的 GPU 声明面（2026-12-04）。
//!
//! 只负责把语义张量接到 `qsa.sparse_attention` 算子；indexer 选择仍由
//! 调用方提供（CPU 参考 = `qsa_ref::select_indices`，未来 GPU indexer 同形）。
//!
//! 输入契约：
//! - `q [T, Hq, D]` / `k,v [T, Hkv, D]` / `gate [T, Hq, D]`，F16；
//! - `selection [T, W]` U32（-1 空槽；逻辑 token 下标，严格 <= t）；
//! - `valid [T]` U32（每行非空槽数；调用方负责非空/因果/越界预校验）。
//!
//! 输出 `[T, Hq, D]` F16；`o_proj` 前再 reshape 成 `[T, Hq*D]`。

use crate::contract::Dtype;
use crate::env::KvQuant;
use crate::module::KvInt8Planes;
use crate::ops::SemanticKernel;
use crate::TensorOps;

fn poison(q: &TensorOps, detail: String) -> TensorOps {
    TensorOps::poisoned(q.dtype, q.shape().to_vec(), detail)
}

/// 张量元素数（`TensorOps` 只有 shape，没有 len）。
fn numel(t: &TensorOps) -> usize {
    t.shape().iter().product()
}

/// 声明一次 QSA sparse GQA。
pub fn sparse_attention(
    q: &TensorOps,
    k: &TensorOps,
    v: &TensorOps,
    gate: &TensorOps,
    selection: &TensorOps,
    valid: &TensorOps,
) -> TensorOps {
    let qs = q.shape();
    if qs.len() != 3 {
        return poison(q, format!("QSA: q 必须是 [T,Hq,D]，得到 {qs:?}"));
    }
    let (t, hq, d) = (qs[0], qs[1], qs[2]);
    let ks = k.shape();
    let vs = v.shape();
    let gs = gate.shape();
    let ss = selection.shape();
    let vl = valid.shape();
    if ks.len() != 3 || ks[0] != t || ks[2] != d {
        return poison(q, format!("QSA: k {ks:?} 与 q [{t},{hq},{d}] 不匹配"));
    }
    let hkv = ks[1];
    if vs != [t, hkv, d] {
        return poison(q, format!("QSA: v {vs:?} 与 k {ks:?} 不匹配"));
    }
    if gs != [t, hq, d] {
        return poison(q, format!("QSA: gate {gs:?} 与 q [{t},{hq},{d}] 不匹配"));
    }
    if ss.len() != 2 || ss[0] != t {
        return poison(q, format!("QSA: selection {ss:?} 必须是 [T,W]"));
    }
    let w = ss[1];
    if vl != [t] {
        return poison(q, format!("QSA: valid {vl:?} 必须是 [T]"));
    }
    if q.dtype != Dtype::F16 || k.dtype != Dtype::F16 || v.dtype != Dtype::F16 {
        return poison(
            q,
            format!(
                "QSA: q/k/v 只接 F16，得到 {:?}/{:?}/{:?}",
                q.dtype, k.dtype, v.dtype
            ),
        );
    }
    if gate.dtype != Dtype::F16 {
        return poison(q, format!("QSA: gate 只接 F16，得到 {:?}", gate.dtype));
    }
    if selection.dtype != Dtype::U32 || valid.dtype != Dtype::U32 {
        return poison(
            q,
            format!(
                "QSA: selection/valid 必须是 U32，得到 {:?}/{:?}",
                selection.dtype, valid.dtype
            ),
        );
    }
    if hq == 0 || hkv == 0 || !hq.is_multiple_of(hkv) {
        return poison(q, format!("QSA: Hq {hq} 不能被 Hkv {hkv} 整除"));
    }
    if d != 256 {
        return poison(q, format!("QSA: 当前核只接 D=256，得到 {d}"));
    }
    if w == 0 {
        return poison(q, "QSA: selection 行宽 W 不能为 0".to_string());
    }

    TensorOps::call(SemanticKernel::QsaSparseAttention)
        .arg(q)
        .arg(k)
        .arg(v)
        .arg(gate)
        .arg(selection)
        .arg(valid)
        .arg_i32(t as i32)
        .arg_i32(hq as i32)
        .arg_i32(hkv as i32)
        .arg_i32(d as i32)
        .arg_i32(w as i32)
        .with_shape(Dtype::F16, vec![t, hq, d])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tensors() -> (
        TensorOps,
        TensorOps,
        TensorOps,
        TensorOps,
        TensorOps,
        TensorOps,
    ) {
        let (t, hq, hkv, d, w) = (2usize, 4usize, 2usize, 256usize, 7usize);
        (
            TensorOps::zeros(Dtype::F16, vec![t, hq, d]),
            TensorOps::zeros(Dtype::F16, vec![t, hkv, d]),
            TensorOps::zeros(Dtype::F16, vec![t, hkv, d]),
            TensorOps::zeros(Dtype::F16, vec![t, hq, d]),
            TensorOps::zeros(Dtype::U32, vec![t, w]),
            TensorOps::zeros(Dtype::U32, vec![t]),
        )
    }

    #[test]
    fn declaration_shape_is_t_hq_d() {
        let (q, k, v, g, s, valid) = tensors();
        let out = sparse_attention(&q, &k, &v, &g, &s, &valid);
        assert_eq!(out.shape(), [2, 4, 256]);
        assert!(!out.is_poisoned());
    }

    #[test]
    fn bad_shapes_are_explicitly_poisoned() {
        let (q, k, v, g, s, valid) = tensors();
        let bad_k = TensorOps::zeros(Dtype::F16, vec![2, 1, 128]);
        assert!(sparse_attention(&q, &bad_k, &v, &g, &s, &valid).is_poisoned());
        let bad_s = TensorOps::zeros(Dtype::I8, vec![2, 7]);
        assert!(sparse_attention(&q, &k, &v, &g, &bad_s, &valid).is_poisoned());
        let bad_d = TensorOps::zeros(Dtype::F16, vec![2, 4, 128]);
        assert!(sparse_attention(&bad_d, &k, &v, &g, &s, &valid).is_poisoned());
    }
}

/// QSA indexer：4-token group 压缩（raw K → mean → zero-centered RMSNorm →
/// group 首 token partial RoPE）。输出 `group_keys [G,D]` F32。
#[allow(clippy::too_many_arguments)] // 显式参数按契约展开
pub fn compress_groups(
    k: &TensorOps,
    w: &TensorOps,
    cos: &TensorOps,
    sin: &TensorOps,
    t: usize,
    d: usize,
    r: usize,
    eps: f32,
) -> TensorOps {
    let shape = vec![t / 4, d];
    if t < 4 || d == 0 {
        return TensorOps::poisoned(
            Dtype::F32,
            shape,
            format!("QSA compress: T={t} 必须 >=4（至少一个完整 group）"),
        );
    }
    if r == 0 || r > d || !r.is_multiple_of(2) {
        return TensorOps::poisoned(
            Dtype::F32,
            shape,
            format!("QSA compress: R={r} 必须为正偶数且 <= D={d}"),
        );
    }
    if k.shape() != [t, d] || w.shape() != [d] {
        return TensorOps::poisoned(
            Dtype::F32,
            shape,
            format!(
                "QSA compress: k {:?} / w {:?} 与 T={t},D={d} 不符",
                k.shape(),
                w.shape()
            ),
        );
    }
    let half = r / 2;
    let cos_stride = cos.shape().get(1).copied().unwrap_or(0);
    if cos.shape().first().copied().unwrap_or(0) < t
        || sin.shape().first().copied().unwrap_or(0) < t
        || cos_stride < half
        || sin.shape().get(1).copied().unwrap_or(0) < half
    {
        return TensorOps::poisoned(
            Dtype::F32,
            shape,
            format!(
                "QSA compress: cos {:?} / sin {:?} 需 [>=T, >=R/2]，T={t}, R={r}",
                cos.shape(),
                sin.shape()
            ),
        );
    }
    if k.dtype != Dtype::F16
        || w.dtype != Dtype::F16
        || cos.dtype != Dtype::F16
        || sin.dtype != Dtype::F16
    {
        return TensorOps::poisoned(
            Dtype::F32,
            shape,
            format!(
                "QSA compress: k/w/cos/sin 只接 F16，得到 {:?}/{:?}/{:?}/{:?}",
                k.dtype, w.dtype, cos.dtype, sin.dtype
            ),
        );
    }
    let g = t / 4;
    TensorOps::call(SemanticKernel::QsaCompressGroups)
        .arg(k)
        .arg(w)
        .arg(cos)
        .arg(sin)
        .arg_i32(t as i32)
        .arg_i32(d as i32)
        .arg_i32(r as i32)
        .arg_i32(cos_stride as i32)
        .arg_i32(g as i32)
        .arg_f32(eps)
        .with_shape(Dtype::F32, vec![g, d])
}

/// QSA indexer：稳定 top-k group + 展开 selection。
///
/// 返回 `(selection [T,W] U32, valid [T] U32)`。`selection` 是 scratch
/// 输入（核写入），`valid` 是 `CallDst` 输出；两输出同一次发射完成。
///
/// **消费纪律**：后续 sparse attention 必须同时依赖 `selection` 与 `valid`
/// （两件都作为 parent），否则图拓扑只保证 scratch 分配、不保证 select 核
/// 已执行。
#[allow(clippy::too_many_arguments)] // 显式参数按契约展开
pub fn indexer_select(
    q: &TensorOps,
    group_keys: &TensorOps,
    t: usize,
    g: usize,
    hq: usize,
    d: usize,
    budget: usize,
    compress: usize,
    w: usize,
) -> (TensorOps, TensorOps) {
    let sel_shape = vec![t, w];
    let valid_shape = vec![t];
    let bad = |detail: String| {
        (
            TensorOps::poisoned(Dtype::U32, sel_shape.clone(), detail.clone()),
            TensorOps::poisoned(Dtype::U32, valid_shape.clone(), detail),
        )
    };
    if t == 0 || g == 0 || hq == 0 || d == 0 || compress == 0 {
        return bad("QSA select: T/G/Hq/D/compress 必须 > 0".into());
    }
    if budget == 0 || !budget.is_multiple_of(compress) || w != budget + compress - 1 {
        return bad(format!(
            "QSA select: budget={budget} compress={compress} W={w}（需 W=budget+compress-1 且整除）"
        ));
    }
    if q.shape() != [t, hq, d] {
        return bad(format!("QSA select: q {:?} ≠ [{t},{hq},{d}]", q.shape()));
    }
    if group_keys.shape() != [g, d] {
        return bad(format!(
            "QSA select: group_keys {:?} ≠ [{g},{d}]",
            group_keys.shape()
        ));
    }
    if q.dtype != Dtype::F16 || group_keys.dtype != Dtype::F32 {
        return bad(format!(
            "QSA select: q/group_keys 只接 F16/F32，得到 {:?}/{:?}",
            q.dtype, group_keys.dtype
        ));
    }
    if g != t / compress {
        return bad(format!(
            "QSA select: G={g} ≠ floor(T={t}/compress={compress})"
        ));
    }

    // selection = scratch（核写）；valid = CallDst 输出（同一次发射）。
    let selection = TensorOps::uninit(Dtype::U32, sel_shape);
    let valid = TensorOps::call_dst(
        &TensorOps::uninit(Dtype::U32, valid_shape),
        SemanticKernel::QsaIndexerSelect,
    )
    .arg(q)
    .arg(group_keys)
    .arg_i32(t as i32)
    .arg_i32(g as i32)
    .arg_i32(hq as i32)
    .arg_i32(d as i32)
    .arg_i32(budget as i32)
    .arg_i32(compress as i32)
    .arg_i32(w as i32)
    .arg_i32(0)
    .arg(&selection)
    .with_shape(Dtype::U32, vec![t]);
    (selection, valid)
}

#[cfg(test)]
mod indexer_tests {
    use super::*;

    #[test]
    fn compress_declares_group_keys_shape() {
        let (t, d, r) = (8usize, 128usize, 64usize);
        let k = TensorOps::zeros(Dtype::F16, vec![t, d]);
        let w = TensorOps::zeros(Dtype::F16, vec![d]);
        let cos = TensorOps::zeros(Dtype::F16, vec![t, r]);
        let sin = TensorOps::zeros(Dtype::F16, vec![t, r]);
        let out = compress_groups(&k, &w, &cos, &sin, t, d, r, 1e-6);
        assert_eq!(out.shape(), [2, 128]);
        assert_eq!(out.dtype, Dtype::F32);
        assert!(!out.is_poisoned());
    }

    #[test]
    fn select_declares_selection_and_valid() {
        let (t, g, hq, d, budget, compress) = (8usize, 2usize, 4usize, 128usize, 4usize, 4usize);
        let w = budget + compress - 1;
        let q = TensorOps::zeros(Dtype::F16, vec![t, hq, d]);
        let gk = TensorOps::zeros(Dtype::F32, vec![g, d]);
        let (sel, valid) = indexer_select(&q, &gk, t, g, hq, d, budget, compress, w);
        assert_eq!(sel.shape(), [t, w]);
        assert_eq!(sel.dtype, Dtype::U32);
        assert_eq!(valid.shape(), [t]);
        assert_eq!(valid.dtype, Dtype::U32);
        assert!(!sel.is_poisoned());
        assert!(!valid.is_poisoned());
    }

    #[test]
    fn select_rejects_bad_geometry() {
        let q = TensorOps::zeros(Dtype::F16, vec![8, 4, 128]);
        let gk = TensorOps::zeros(Dtype::F32, vec![2, 128]);
        let (sel, valid) = indexer_select(&q, &gk, 8, 2, 4, 128, 4, 4, 999);
        assert!(sel.is_poisoned());
        assert!(valid.is_poisoned());
    }
}

/// 把 Rope 半表 `[P,R/2]` 与当前 `pos [T]` 展开成 QSA indexer 需要的
/// duplicated `cos/sin [T,R]`（同一块 `[2,T,R]` 的两个连续视图）。
pub fn rope_tables(
    cos_half: &TensorOps,
    sin_half: &TensorOps,
    pos: &TensorOps,
    t: usize,
    r: usize,
) -> (TensorOps, TensorOps) {
    let half = r / 2;
    let bad = |detail: String| {
        (
            TensorOps::poisoned(Dtype::F16, vec![t, r], detail.clone()),
            TensorOps::poisoned(Dtype::F16, vec![t, r], detail),
        )
    };
    if t == 0 || r == 0 || !r.is_multiple_of(2) {
        return bad(format!("QSA rope_tables: T={t}/R={r} 非法"));
    }
    if cos_half.shape().len() != 2
        || sin_half.shape() != cos_half.shape()
        || cos_half.shape()[1] != half
    {
        return bad(format!(
            "QSA rope_tables: cos {:?}/sin {:?} 与 R/2={half} 不符",
            cos_half.shape(),
            sin_half.shape()
        ));
    }
    if pos.shape() != [t] {
        return bad(format!("QSA rope_tables: pos {:?} ≠ [{t}]", pos.shape()));
    }
    if cos_half.dtype != Dtype::F16 || sin_half.dtype != Dtype::F16 || pos.dtype != Dtype::F32 {
        return bad(format!(
            "QSA rope_tables: cos/sin/pos 只接 F16/F16/F32，得到 {:?}/{:?}/{:?}",
            cos_half.dtype, sin_half.dtype, pos.dtype
        ));
    }
    let packed = TensorOps::call(SemanticKernel::QsaRopeExpand)
        .arg(cos_half)
        .arg(sin_half)
        .arg(pos)
        .arg_i32(t as i32)
        .arg_i32(half as i32)
        .arg_i32(r as i32)
        .with_shape(Dtype::F16, vec![2, t, r]);
    (
        packed.slice_view(0, vec![t, r]),
        packed.slice_view(t * r, vec![t, r]),
    )
}

#[cfg(test)]
mod rope_tests {
    use super::*;

    #[test]
    fn rope_expand_declares_two_views() {
        let (t, r, p) = (2usize, 64usize, 16usize);
        let cos = TensorOps::zeros(Dtype::F16, vec![p, r / 2]);
        let sin = TensorOps::zeros(Dtype::F16, vec![p, r / 2]);
        let pos = TensorOps::zeros(Dtype::F32, vec![t]);
        let (c, s) = rope_tables(&cos, &sin, &pos, t, r);
        assert_eq!(c.shape(), [t, r]);
        assert_eq!(s.shape(), [t, r]);
        assert!(!c.is_poisoned());
        assert!(!s.is_poisoned());
    }

    #[test]
    fn rope_expand_rejects_bad_half() {
        let cos = TensorOps::zeros(Dtype::F16, vec![16, 16]);
        let sin = TensorOps::zeros(Dtype::F16, vec![16, 16]);
        let pos = TensorOps::zeros(Dtype::F32, vec![2]);
        let (c, s) = rope_tables(&cos, &sin, &pos, 2, 64);
        assert!(c.is_poisoned());
        assert!(s.is_poisoned());
    }
}

/// D2 raw store：把当前 chunk 的 raw K 写入 ring。
///
/// `ring` 是持久缓存（F16 `[slots,D]`），本函数用 `CallDst` 原地写并返回
/// 同一块别名。
pub fn prepare_raw(
    k: &TensorOps,
    ring_slots: &TensorOps,
    ring: &TensorOps,
    t: usize,
    d: usize,
) -> TensorOps {
    let rs = ring.shape();
    if k.shape() != [t, d] || ring_slots.shape() != [t] || rs.len() != 2 || rs[1] != d {
        return TensorOps::poisoned(
            Dtype::F16,
            rs.to_vec(),
            format!(
                "QSA prepare_raw: k {:?} / slots {:?} / ring {:?} 与 T={t},D={d} 不符",
                k.shape(),
                ring_slots.shape(),
                rs
            ),
        );
    }
    if k.dtype != Dtype::F16 || ring.dtype != Dtype::F16 || ring_slots.dtype != Dtype::U32 {
        return TensorOps::poisoned(
            Dtype::F16,
            rs.to_vec(),
            format!(
                "QSA prepare_raw: k/ring/slots dtype 必须是 F16/F16/U32，得到 {:?}/{:?}/{:?}",
                k.dtype, ring.dtype, ring_slots.dtype
            ),
        );
    }
    TensorOps::call_dst(ring, SemanticKernel::QsaPrepareRaw)
        .arg(k)
        .arg(ring_slots)
        .arg_i32(t as i32)
        .arg_i32(d as i32)
        .with_shape(Dtype::F16, rs.to_vec())
}

/// D2 跨 chunk group compress：按 `k_work` 取当前 chunk 或 carry 的 raw key，
/// 写 compressed cache（`CallDst` 原地别名）。
///
/// `compressed.dtype` 二选一：**F16** = 生产 cache（与主 KV 同 dtype、与
/// `QsaBank` 块账一致）；**F32** = 对拍/探针档。两支语义逐字一致。
#[allow(clippy::too_many_arguments)]
pub fn prepare_compress(
    k: &TensorOps,
    carry: &TensorOps,
    carry_len: &TensorOps,
    k_norm: &TensorOps,
    group_cos: &TensorOps,
    group_sin: &TensorOps,
    work_seq: &TensorOps,
    work_group: &TensorOps,
    work_slot: &TensorOps,
    seq_base: &TensorOps,
    query_start: &TensorOps,
    dep: &TensorOps,
    compressed: &TensorOps,
    t: usize,
    d: usize,
    r: usize,
    w: usize,
    eps: f32,
) -> TensorOps {
    let cs = compressed.shape();
    let bad = |detail: String| TensorOps::poisoned(compressed.dtype, cs.to_vec(), detail);
    let carry_shape = carry.shape();
    if carry_shape.len() != 3 || carry_shape[1] != 3 || carry_shape[2] != d {
        return bad(format!(
            "QSA prepare_compress: carry {:?} 必须是 [S,3,{d}]",
            carry_shape
        ));
    }
    let s = carry_shape[0];
    if k.shape() != [t, d]
        || carry_len.shape() != [s]
        || k_norm.shape() != [d]
        || group_cos.shape() != [w, r]
        || group_sin.shape() != [w, r]
        || work_seq.shape() != [w]
        || work_group.shape() != [w]
        || work_slot.shape() != [w]
        || seq_base.shape() != [s]
        || query_start.shape() != [s + 1]
        || dep.shape().iter().product::<usize>() == 0
        || cs.len() != 2
        || cs[1] != d
    {
        return bad(format!(
            "QSA prepare_compress: 形状不匹配 k {:?} carry {:?} len {:?} norm {:?} cos {:?} work ({:?},{:?},{:?}) base {:?} compressed {:?}",
            k.shape(),
            carry_shape,
            carry_len.shape(),
            k_norm.shape(),
            group_cos.shape(),
            work_seq.shape(),
            work_group.shape(),
            work_slot.shape(),
            seq_base.shape(),
            cs
        ));
    }
    if k.dtype != Dtype::F16
        || carry.dtype != Dtype::F16
        || k_norm.dtype != Dtype::F16
        || group_cos.dtype != Dtype::F16
        || group_sin.dtype != Dtype::F16
        || carry_len.dtype != Dtype::U32
        || work_seq.dtype != Dtype::U32
        || work_group.dtype != Dtype::U32
        || work_slot.dtype != Dtype::U32
        || seq_base.dtype != Dtype::U32
        || query_start.dtype != Dtype::U32
        || dep.dtype != Dtype::F16
        || !matches!(compressed.dtype, Dtype::F16 | Dtype::F32)
    {
        return bad("QSA prepare_compress: dtype 组合不合法".into());
    }
    let op = match compressed.dtype {
        Dtype::F16 => SemanticKernel::QsaPrepareCompressF16Out,
        _ => SemanticKernel::QsaPrepareCompress,
    };
    TensorOps::call_dst(compressed, op)
        .arg(k)
        .arg(carry)
        .arg(carry_len)
        .arg(k_norm)
        .arg(group_cos)
        .arg(group_sin)
        .arg(work_seq)
        .arg(work_group)
        .arg(work_slot)
        .arg(seq_base)
        .arg(query_start)
        .arg(dep)
        .arg_i32(t as i32)
        .arg_i32(d as i32)
        .arg_i32(r as i32)
        .arg_i32(w as i32)
        .arg_f32(eps)
        .with_shape(compressed.dtype, cs.to_vec())
}

/// D2 carry 更新：返回 `(carry_out [S,3,D] F16, carry_len_out [S] U32)`。
#[allow(clippy::too_many_arguments)]
pub fn carry_update(
    k: &TensorOps,
    query_start: &TensorOps,
    seq_base: &TensorOps,
    carry_in: &TensorOps,
    carry_len_in: &TensorOps,
    dep: &TensorOps,
    t: usize,
    d: usize,
) -> (TensorOps, TensorOps) {
    let cshape = carry_in.shape();
    let bad = |detail: String| {
        (
            TensorOps::poisoned(Dtype::F16, cshape.to_vec(), detail.clone()),
            TensorOps::poisoned(
                Dtype::U32,
                vec![cshape.first().copied().unwrap_or(0)],
                detail,
            ),
        )
    };
    if cshape.len() != 3 || cshape[1] != 3 || cshape[2] != d {
        return bad(format!(
            "QSA carry_update: carry_in {:?} 必须是 [S,3,{d}]",
            cshape
        ));
    }
    let s = cshape[0];
    if k.shape() != [t, d]
        || query_start.shape() != [s + 1]
        || seq_base.shape() != [s]
        || carry_len_in.shape() != [s]
        || dep.shape().iter().product::<usize>() == 0
    {
        return bad(format!(
            "QSA carry_update: 形状不匹配 k {:?} query_start {:?} base {:?} len {:?}",
            k.shape(),
            query_start.shape(),
            seq_base.shape(),
            carry_len_in.shape()
        ));
    }
    if k.dtype != Dtype::F16
        || carry_in.dtype != Dtype::F16
        || query_start.dtype != Dtype::U32
        || seq_base.dtype != Dtype::U32
        || carry_len_in.dtype != Dtype::U32
        || dep.dtype != Dtype::F16
    {
        return bad("QSA carry_update: dtype 组合不合法".into());
    }
    let carry_out = TensorOps::uninit(Dtype::F16, vec![s, 3, d]);
    let carry_len_out = TensorOps::call_dst(
        &TensorOps::uninit(Dtype::U32, vec![s]),
        SemanticKernel::QsaCarryUpdate,
    )
    .arg(k)
    .arg(query_start)
    .arg(seq_base)
    .arg(carry_in)
    .arg(carry_len_in)
    .arg(dep)
    .arg_i32(s as i32)
    .arg_i32(d as i32)
    .arg_i32(t as i32)
    .arg(&carry_out)
    .with_shape(Dtype::U32, vec![s]);
    (carry_out, carry_len_out)
}

/// D2 **原地** carry 更新：`carry`（[S,3,D] F16）与 `carry_len`（[S] U32）
/// 既是输入也是输出（持久块；跨 chunk/跨步存活）。
///
/// 返回 `carry_len` 的别名节点（供下游当**树序依赖边**）；`carry` 的写入是
/// 同一次发射的副作用。核内已支持 `carry_out == carry_in`（先读旧值再写）。
///
/// 为什么必须原地：解释器从根反推执行（无副作用队列），carry 必须逐 chunk
/// 持久；如果把新 carry 当普通返回值，就必须由引擎换绑——契约面会多一条
/// "层 → runner 回传"的旁路（用户律：接口不唯一）。
#[allow(clippy::too_many_arguments)]
pub fn carry_update_inplace(
    k: &TensorOps,
    query_start: &TensorOps,
    seq_base: &TensorOps,
    carry: &TensorOps,
    carry_len: &TensorOps,
    dep: &TensorOps,
    t: usize,
    d: usize,
) -> TensorOps {
    let cshape = carry.shape();
    let bad = |detail: String| {
        TensorOps::poisoned(
            Dtype::U32,
            vec![cshape.first().copied().unwrap_or(0)],
            detail,
        )
    };
    if cshape.len() != 3 || cshape[1] != 3 || cshape[2] != d {
        return bad(format!(
            "QSA carry_update_inplace: carry {:?} 必须是 [S,3,{d}]",
            cshape
        ));
    }
    let s = cshape[0];
    if k.shape() != [t, d]
        || query_start.shape() != [s + 1]
        || seq_base.shape() != [s]
        || carry_len.shape() != [s]
        || dep.shape().iter().product::<usize>() == 0
    {
        return bad(format!(
            "QSA carry_update_inplace: 形状不匹配 k {:?} query_start {:?} base {:?} len {:?}",
            k.shape(),
            query_start.shape(),
            seq_base.shape(),
            carry_len.shape()
        ));
    }
    if k.dtype != Dtype::F16
        || carry.dtype != Dtype::F16
        || query_start.dtype != Dtype::U32
        || seq_base.dtype != Dtype::U32
        || carry_len.dtype != Dtype::U32
        || dep.dtype != Dtype::F16
    {
        return bad("QSA carry_update_inplace: dtype 组合不合法".into());
    }
    // 槽序 = .cu：k, query_start, seq_base, carry_in, carry_len_in, dep,
    // S, D, T, carry_out, carry_len_out(=dst)。carry_out 走普通入参
    // （原地别名），dst = carry_len。
    TensorOps::call_dst(carry_len, SemanticKernel::QsaCarryUpdate)
        .arg(k)
        .arg(query_start)
        .arg(seq_base)
        .arg(carry)
        .arg(carry_len)
        .arg(dep)
        .arg_i32(s as i32)
        .arg_i32(d as i32)
        .arg_i32(t as i32)
        .arg(carry)
        .with_shape(Dtype::U32, vec![s])
}

#[cfg(test)]
mod prepare_tests {
    use super::*;

    #[test]
    fn prepare_raw_declares_alias() {
        let (t, d, slots) = (4usize, 8usize, 8usize);
        let k = TensorOps::zeros(Dtype::F16, vec![t, d]);
        let slots_t = TensorOps::zeros(Dtype::U32, vec![t]);
        let ring = TensorOps::zeros(Dtype::F16, vec![slots, d]);
        let out = prepare_raw(&k, &slots_t, &ring, t, d);
        assert_eq!(out.shape(), [slots, d]);
        assert!(!out.is_poisoned());
    }

    #[test]
    fn prepare_compress_declares_alias() {
        let (t, d, r, w, s) = (4usize, 8usize, 4usize, 1usize, 1usize);
        let k = TensorOps::zeros(Dtype::F16, vec![t, d]);
        let carry = TensorOps::zeros(Dtype::F16, vec![s, 3, d]);
        let clen = TensorOps::zeros(Dtype::U32, vec![s]);
        let wnorm = TensorOps::zeros(Dtype::F16, vec![d]);
        let cos = TensorOps::zeros(Dtype::F16, vec![w, r]);
        let sin = TensorOps::zeros(Dtype::F16, vec![w, r]);
        let ws = TensorOps::zeros(Dtype::U32, vec![w]);
        let wg = TensorOps::zeros(Dtype::U32, vec![w]);
        let wslot = TensorOps::zeros(Dtype::U32, vec![w]);
        let base = TensorOps::zeros(Dtype::U32, vec![s]);
        let qstart = TensorOps::zeros(Dtype::U32, vec![s + 1]);
        let dep = TensorOps::zeros(Dtype::F16, vec![1]);
        let comp = TensorOps::zeros(Dtype::F32, vec![8, d]);
        let out = prepare_compress(
            &k, &carry, &clen, &wnorm, &cos, &sin, &ws, &wg, &wslot, &base, &qstart, &dep, &comp,
            t, d, r, w, 1e-6,
        );
        assert_eq!(out.shape(), [8, d]);
        assert!(!out.is_poisoned());
    }

    #[test]
    fn carry_update_declares_outputs() {
        let (t, d, s) = (1usize, 8usize, 1usize);
        let k = TensorOps::zeros(Dtype::F16, vec![t, d]);
        let qs = TensorOps::zeros(Dtype::U32, vec![s + 1]);
        let base = TensorOps::zeros(Dtype::U32, vec![s]);
        let cin = TensorOps::zeros(Dtype::F16, vec![s, 3, d]);
        let clin = TensorOps::zeros(Dtype::U32, vec![s]);
        let dep = TensorOps::zeros(Dtype::F16, vec![1]);
        let (cout, clout) = carry_update(&k, &qs, &base, &cin, &clin, &dep, t, d);
        assert_eq!(cout.shape(), [s, 3, d]);
        assert_eq!(clout.shape(), [s]);
        assert!(!cout.is_poisoned());
        assert!(!clout.is_poisoned());
    }
}

/// **selection 宽度 `W`**（结构性,2026-12-07）。
///
/// 旧口径 = `budget + compress - 1`（2048+3）—— 与"本步实际可见多少 token"
/// 无关；而 attention 核**按 W 逐条循环**（跳 -1）⇒ T=907 的 prefill 每查询
/// 白跑 9 倍循环。新口径 = `min(budget, 可见 token 上界) + compress - 1`：
/// 上界由引擎按 `max(visible_groups) * compress` 给出（host 已知），
/// 对长上下文自然退回旧口径；decode 图档传 `None`（图里 W 必须冻结）。
pub(crate) fn w_for(budget: usize, compress: usize, w_cap: Option<usize>) -> usize {
    match w_cap {
        Some(cap) => (budget.min(cap)) + compress - 1,
        None => budget + compress - 1,
    }
}

/// D3 paged indexer top-k：compressed cache 走主 block table。
///
/// `block_table` 用 U32（kernel 按 int 读）；`selection` 是 scratch 输入、
/// `valid` 是 CallDst 输出，两输出同一次发射。
///
/// `gmax` = **单请求最大可见 group 数上界**（不是池总行数：核内 `scores`
/// smem 按它分配）。必须 `gmax <= 池压缩行总数`，且足够大（≥ 最长上下文 /
/// compress），否则 top-k 会截断可见范围。
#[allow(clippy::too_many_arguments)]
pub fn indexer_select_paged(
    q: &TensorOps,
    k_cache: &TensorOps,
    block_table: &TensorOps,
    token_to_req: &TensorOps,
    visible: &TensorOps,
    logical_pos: &TensorOps,
    t: usize,
    gmax: usize,
    hq: usize,
    d: usize,
    budget: usize,
    compress: usize,
    w_cap: Option<usize>, // Some(可见 token 上界) ⇒ W 按实际可见缩（结构性提速）
) -> (TensorOps, TensorOps) {
    let w = w_for(budget, compress, w_cap);
    let kshape = k_cache.shape();
    let bshape = block_table.shape();
    let bad = |detail: String| {
        (
            TensorOps::poisoned(Dtype::U32, vec![t, w], detail.clone()),
            TensorOps::poisoned(Dtype::U32, vec![t], detail),
        )
    };
    if kshape.len() != 4 || q.shape() != [t, hq, d] || kshape[3] != d {
        return bad(format!(
            "QSA select_paged: q {:?} / k_cache {:?} 与 T={t},Hq={hq},D={d} 不符",
            q.shape(),
            kshape
        ));
    }
    let states = kshape[1];
    let gmax_pool = kshape[0] * states;
    if gmax == 0 || gmax > gmax_pool {
        return bad(format!(
            "QSA select_paged: gmax {gmax} 非法（池行数 {gmax_pool}）"
        ));
    }
    if bshape.len() != 2
        || token_to_req.shape() != [t]
        || visible.shape() != [t]
        || logical_pos.shape() != [t]
    {
        return bad(format!(
            "QSA select_paged: block_table {:?} / token_to_req {:?} / visible {:?} / pos {:?} 不符",
            bshape,
            token_to_req.shape(),
            visible.shape(),
            logical_pos.shape()
        ));
    }
    if q.dtype != Dtype::F16
        || k_cache.dtype != Dtype::F16
        || block_table.dtype != Dtype::U32
        || token_to_req.dtype != Dtype::U32
        || visible.dtype != Dtype::U32
        || logical_pos.dtype != Dtype::U32
    {
        return bad("QSA select_paged: dtype 组合不合法".into());
    }
    if budget == 0 || compress == 0 || !budget.is_multiple_of(compress) || gmax == 0 {
        return bad("QSA select_paged: budget/compress/G_max 非法".into());
    }
    let selection = TensorOps::uninit(Dtype::U32, vec![t, w]);
    // T≤8 的长上下文档一律走 group 维 split（2026-12-15）：旧条件只在
    // gmax 1024..=4096 用 split，>BIG_GMAX（16k ctx 以上）误走 big 单 CTA
    // 流式核（grid=T，仅 5 个 CTA，ncu/台子 G=65536 实测 949µs vs split
    // 196µs，4.8×）；split 本身支持 G_max 到 262K 且逐位同一。短 ctx 仍
    // 走 O(G²) 小核；split 的 gb 上限 1024 由 driver 响亮校验。
    let split = t <= 8 && gmax >= 1024 && budget / compress <= 1024;
    let (kernel, scores, sel, ctr) = if split {
        let gb = budget / compress;
        (
            SemanticKernel::QsaIndexerSelectPagedSplit,
            Some(TensorOps::uninit(Dtype::F32, vec![t, gmax])),
            Some(TensorOps::uninit(Dtype::U32, vec![t, gb])),
            Some(TensorOps::zeros(Dtype::U32, vec![t])),
        )
    } else {
        let kernel = if gmax > crate::layers::qwen4::qsa::paged::BIG_GMAX {
            SemanticKernel::QsaIndexerSelectPagedBig
        } else {
            SemanticKernel::QsaIndexerSelectPaged
        };
        (kernel, None, None, None)
    };
    let mut call = TensorOps::call_dst(&TensorOps::uninit(Dtype::U32, vec![t]), kernel)
        .arg(q)
        .arg(k_cache)
        .arg(block_table)
        .arg(token_to_req)
        .arg(visible)
        .arg(logical_pos)
        .arg_i32(t as i32)
        .arg_i32(gmax as i32)
        .arg_i32(hq as i32)
        .arg_i32(d as i32)
        .arg_i32(budget as i32)
        .arg_i32(compress as i32)
        .arg_i32(w as i32)
        .arg_i32(states as i32)
        .arg_i32(bshape[1] as i32);
    if let (Some(scores), Some(sel), Some(ctr)) = (scores.as_ref(), sel.as_ref(), ctr.as_ref()) {
        call = call.arg(scores).arg(sel).arg(ctr);
    }
    let valid = call.arg(&selection).with_shape(Dtype::U32, vec![t]);
    (selection, valid)
}

/// D4 paged sparse attention：逻辑 token 经主 block table 翻物理页。
///
/// `block_table` 用主 KV 的 F32 物理块号；K/V 同构都是 kNHD
/// `[nb,page,Hkv,D]`（kv 布局统一契约 P6-A 后的唯一布局）。
#[allow(clippy::too_many_arguments)]
pub fn sparse_attention_paged(
    q: &TensorOps,
    k: &TensorOps,
    v: &TensorOps,
    gate: &TensorOps,
    selection: &TensorOps,
    valid: &TensorOps,
    block_table: &TensorOps,
    token_to_req: &TensorOps,
    dep: &TensorOps,
    t: usize,
    hq: usize,
    hkv: usize,
    d: usize,
    w: usize,
    budget: usize,
) -> TensorOps {
    let ks = k.shape();
    let vs = v.shape();
    let bs = block_table.shape();
    let bad = |detail: String| TensorOps::poisoned(Dtype::F16, vec![t, hq, d], detail);
    if q.shape() != [t, hq, d]
        || gate.shape() != [t, hq, d]
        || selection.shape() != [t, w]
        || valid.shape() != [t]
        || token_to_req.shape() != [t]
        || dep.shape().iter().product::<usize>() == 0
        || bs.len() != 2
    {
        return bad(format!(
            "QSA paged attention: q {:?} gate {:?} sel {:?} valid {:?} bt {:?} t2r {:?}",
            q.shape(),
            gate.shape(),
            selection.shape(),
            valid.shape(),
            bs,
            token_to_req.shape()
        ));
    }
    // 声明面沿用池的「classic 视图」：K `[nb,hkv,hd/x,page,x]` /
    // V `[nb,hkv,hd,page]`（C1：shape 只是客户端标注；**寻址**在核内是 kNHD
    // `[nb,page,hkv,hd]` 扁平——与 K0 写核逐字同源）。
    if ks.len() != 5 || vs.len() != 4 {
        return bad(format!(
            "QSA paged attention: k {:?} / v {:?} 秩不符（期望 K=5 / V=4 的池视图）",
            ks, vs
        ));
    }
    let (nb, page, x) = (ks[0], ks[3], ks[4]);
    if vs[0] != nb
        || vs[1] != hkv
        || vs[2] != d
        || vs[3] != page
        || ks[1] != hkv
        || ks[2] * x != d
        || x == 0
        || !d.is_multiple_of(x)
        || page == 0
    {
        return bad(format!(
            "QSA paged attention: k {:?} / v {:?} 与 Hkv={hkv},D={d} 不符",
            ks, vs
        ));
    }
    if q.dtype != Dtype::F16
        || k.dtype != Dtype::F16
        || v.dtype != Dtype::F16
        || gate.dtype != Dtype::F16
        || selection.dtype != Dtype::U32
        || valid.dtype != Dtype::U32
        || block_table.dtype != Dtype::F32
        || token_to_req.dtype != Dtype::U32
        || dep.dtype != Dtype::U32
    {
        return bad("QSA paged attention: dtype 组合不合法".into());
    }
    // **budget 是可见 group 槽上界，不是 selection 行宽**（2026-12-07 回退）。
    // warp 档以 `valid[t]` 收束 `group_end`，budget > W 时不会越过本行；
    // 旧 `budget_for` 把 budget 缩到 `w_cap` 会让 indexer 只选少量 group，
    // 投机接受率 3.53→2.3。tok8 档已停用（它不读 valid[]，会越行）。
    TensorOps::call(SemanticKernel::QsaSparseAttentionPaged)
        .arg(q)
        .arg(k)
        .arg(v)
        .arg(gate)
        .arg(selection)
        .arg(valid)
        .arg(block_table)
        .arg(token_to_req)
        .arg(dep)
        .arg_i32(t as i32)
        .arg_i32(hq as i32)
        .arg_i32(hkv as i32)
        .arg_i32(d as i32)
        .arg_i32(w as i32)
        .arg_i32(budget as i32)
        .arg_i32(page as i32)
        .arg_i32(bs[1] as i32)
        .with_shape(Dtype::F16, vec![t, hq, d])
}

/// **INT8 池档**（2026-12-06；30 系主档 = 双 3090 Ti）。
///
/// 池叶是**扁平 I8**（`StatePool::kv_caches` 的 int8 分支不套 classic 标注），
/// K/V 各带自己的 scale 平面（单源 = `engine/exec/kvpage.rs` 的 INT8 码器）：
///
/// ```text
/// K [nb,page,Hkv,D] i8   Kscale [nb,page,Hkv,8] f16（32 维一组）
/// V [nb,page,Hkv,D] i8   Vscale [nb,page,Hkv]    f16（每 token/头）
/// ```
///
/// 语义与 [`sparse_attention_paged`] 逐字一致；核内读入即反量化。
#[allow(clippy::too_many_arguments)]
pub fn sparse_attention_paged_int8(
    q: &TensorOps,
    k: &TensorOps,
    kscale: &TensorOps,
    v: &TensorOps,
    vscale: &TensorOps,
    gate: &TensorOps,
    selection: &TensorOps,
    valid: &TensorOps,
    block_table: &TensorOps,
    token_to_req: &TensorOps,
    dep: &TensorOps,
    t: usize,
    hq: usize,
    hkv: usize,
    d: usize,
    w: usize,
    page: usize,
) -> TensorOps {
    let bad = |detail: String| TensorOps::poisoned(Dtype::F16, vec![t, hq, d], detail);
    let bs = block_table.shape();
    if q.shape() != [t, hq, d]
        || gate.shape() != [t, hq, d]
        || selection.shape() != [t, w]
        || valid.shape() != [t]
        || token_to_req.shape() != [t]
        || dep.shape().iter().product::<usize>() == 0
        || bs.len() != 2
    {
        return bad(format!(
            "QSA paged attention int8: q {:?} gate {:?} sel {:?} valid {:?} bt {:?} t2r {:?}",
            q.shape(),
            gate.shape(),
            selection.shape(),
            valid.shape(),
            bs,
            token_to_req.shape()
        ));
    }
    if page == 0 || hkv == 0 || d == 0 {
        return bad(format!(
            "QSA paged attention int8: page={page} hkv={hkv} d={d}"
        ));
    }
    let row_elems = hkv * d * page; // 每页每层 K/V 的元素数
    for (name, x) in [("k", k), ("v", v)] {
        if x.dtype != Dtype::I8 || x.shape().len() != 1 {
            return bad(format!(
                "QSA paged attention int8: {name} 必须是扁平 I8 叶，得到 {:?} {:?}",
                x.dtype,
                x.shape()
            ));
        }
        let n = numel(x);
        if n == 0 || !n.is_multiple_of(row_elems) {
            return bad(format!(
                "QSA paged attention int8: {name} 元素数 {} 不是页几何 {row_elems} 的整数倍",
                n
            ));
        }
    }
    if numel(k) != numel(v) {
        return bad(format!(
            "QSA paged attention int8: k/v 池大小不等 {} vs {}",
            numel(k),
            numel(v)
        ));
    }
    let blocks = numel(k) / row_elems;
    let ks_want = blocks * page * hkv * 8;
    let vs_want = blocks * page * hkv;
    if kscale.dtype != Dtype::F16
        || kscale.shape().len() != 1
        || numel(kscale) != ks_want
        || vscale.dtype != Dtype::F16
        || vscale.shape().len() != 1
        || numel(vscale) != vs_want
    {
        return bad(format!(
            "QSA paged attention int8: scale 面不符（K {:?} {:?} 期望 {ks_want}；V {:?} {:?} 期望 {vs_want}）",
            kscale.dtype,
            kscale.shape(),
            vscale.dtype,
            vscale.shape()
        ));
    }
    if q.dtype != Dtype::F16
        || gate.dtype != Dtype::F16
        || selection.dtype != Dtype::U32
        || valid.dtype != Dtype::U32
        || block_table.dtype != Dtype::F32
        || token_to_req.dtype != Dtype::U32
        || dep.dtype != Dtype::U32
    {
        return bad("QSA paged attention int8: dtype 组合不合法".into());
    }
    TensorOps::call(SemanticKernel::QsaSparseAttentionPagedInt8)
        .arg(q)
        .arg(k)
        .arg(kscale)
        .arg(v)
        .arg(vscale)
        .arg(gate)
        .arg(selection)
        .arg(valid)
        .arg(block_table)
        .arg(token_to_req)
        .arg(dep)
        .arg_i32(t as i32)
        .arg_i32(hq as i32)
        .arg_i32(hkv as i32)
        .arg_i32(d as i32)
        .arg_i32(w as i32)
        .arg_i32(page as i32)
        .arg_i32(bs[1] as i32)
        .with_shape(Dtype::F16, vec![t, hq, d])
}

/// **按 cell 分块的 int8 decode 注意力**（2026-12-08 自写）。
///
/// 形态：chunk 核 grid=(ceil(W/64), Hkv)，一 block 64 cells，**一次 K/V 读供
/// G=Hq/Hkv 个头**（q 与页表各只读一次）；值阶段一维一线程 ⇒ 256 B/cell 合并读。
/// 归并核 grid=(T,Hq) 做跨 chunk log-sum-exp + gate。
///
/// 实测（T=1/Hq=16/Hkv=2/D=256/page=32，单元基准 `qsa_chunk_attn_bench`）：
/// vis=128/512/2048 → **68.3 / 68.8 / 68.7 µs**（vis 增大不退化），
/// 现有 warp 核同形状 95 / 182 / 191 µs；输出 max|Δ| ≤ 3e-5（f16 舍入级）。
///
/// 限 **decode（T ≤ 8）**（prefill 仍走 warp 核）；scratch = 静态形状，图捕获安全。
#[allow(clippy::too_many_arguments)]
pub fn sparse_attention_paged_int8_chunk(
    q: &TensorOps,
    k: &TensorOps,
    kscale: &TensorOps,
    v: &TensorOps,
    vscale: &TensorOps,
    gate: &TensorOps,
    // gate 的 (token 跨距, 行跨距, 列偏移)：
    //   紧排 = (0, d, 0)；打包 q_raw = (0, 2·d, d)；合并投影直读 = (n, 2·d, d)
    gtok_stride: usize,
    gstride: usize,
    gof: usize,
    selection: &TensorOps,
    valid: &TensorOps,
    block_table: &TensorOps,
    token_to_req: &TensorOps,
    t: usize,
    hq: usize,
    hkv: usize,
    d: usize,
    w: usize,
    page: usize,
    max_pages: usize,
) -> TensorOps {
    let bad = |m: String| TensorOps::poisoned(Dtype::F16, vec![t, hq, d], m);
    // **T 到 8**（2026-12-08 合并修）：核体本来就按 `blockIdx.z = t` 走
    // （`qsa_chunk_attn_bench` 以 T=8 对 warp 核逐 bit 对拍通过），旧门钉 T==1
    // 与派发器的 `t <= 8` 互相矛盾 ⇒ T=5 的 verify 档整轮毒化（装配期报
    // "sparse_attention_paged 声明毒化"）。多行上限与派发器一致。
    if t == 0 || t > QSA_CHUNK_MAX_T || !hq.is_multiple_of(hkv) || d != 256 || w == 0 || hq / hkv > 8 {
        return bad(format!(
            "QSA chunk 核几何非法：T={t}（接 1..={QSA_CHUNK_MAX_T}）Hq={hq} Hkv={hkv} D={d} W={w}"
        ));
    }
    let g = hq / hkv;
    let n_chunks = w.div_ceil(64);
    // **取址标量必须从形参走**（2026-12-14 刀3 定谳）：这两个形参早先是死的——
    // merge 调用处写死了 `(d, 0)`。站点改成打包直读后，merge 仍按紧排读，
    // 读到的"gate"其实是 q 半段（数值仍有界，不报错、只错几个 token 的 argmax）。
    debug_assert!(gstride >= d && gof + d <= gstride);
    let part = TensorOps::call(SemanticKernel::QsaAttnChunkInt8)
        .arg(q)
        .arg(k)
        .arg(kscale)
        .arg(v)
        .arg(vscale)
        .arg(selection)
        .arg(valid)
        .arg(block_table)
        .arg(token_to_req)
        .arg_i32(t as i32)
        .arg_i32(hq as i32)
        .arg_i32(hkv as i32)
        .arg_i32(d as i32)
        .arg_i32(w as i32)
        .arg_i32(page as i32)
        .arg_i32(max_pages as i32)
        .arg_i32(n_chunks as i32)
        .with_shape(Dtype::F32, vec![t * n_chunks * hkv * g * (d + 2)]);
    TensorOps::call(SemanticKernel::QsaAttnMergeInt8)
        .arg(&part)
        .arg(gate)
        .arg_i32(t as i32)
        .arg_i32(hq as i32)
        .arg_i32(hkv as i32)
        .arg_i32(d as i32)
        .arg_i32(n_chunks as i32)
        // gate 取址 = (token 跨距, 行跨距, 列偏移)。
        .arg_i32(gstride as i32)
        .arg_i32(gof as i32)
        .arg_i32(gtok_stride as i32)
        .with_shape(Dtype::F16, vec![t, hq, d])
}

/// **chunk int8 注意力是否可用的唯一判据**（2026-12-14）。
///
/// 调用点（`qwen4_qsa.rs`）用它决定「gate 要不要打包直读」，派发器用它决定
/// 「走不走 chunk 核」——**两处必须同一函数**，否则会出现「按打包喂、按 warp 读」
/// 的地址错位（这类错位在 torch 金标里表现为整段乱码，很难定位）。
pub(crate) fn chunk_eligible(quant: KvQuant, t: usize, hq: usize, hkv: usize, d: usize) -> bool {
    matches!(quant, KvQuant::Int8)
        && t > 0
        && t <= QSA_CHUNK_MAX_T
        && d == 256
        && hkv > 0
        && hq.is_multiple_of(hkv)
        && hq / hkv <= 8
}

/// **QSA int8 chunk 注意力的行数上限**（2026-12-13 长窗口）。
///
/// 核体（`owl_qsa_attn_chunk_int8`）**本来就对 T 通用**：`blockIdx.z = t`、
/// `int T` 形参、merge 侧 `blockIdx.x = t`，smem 与 T 无关
/// （`driver::qsa_attn_chunk_int8` 的 `smem = 4*(g*d+g*64)+8*64`）⇒ 原先的
/// `t <= 8` 是**验证策略界**（`qsa_chunk_attn_bench` 只对拍到 T=8），不是容量界。
/// 长窗口（T=9..）原先掉进 `QsaPrefillAttnInt8MmaS8`（prefill 张量核）⇒ 实测
/// verify 11.4 → 23.3 ms/轮（+12ms，30 层 ≈ 400µs/层）。抬到结构上限后
/// T=9..16 走同一套 chunk 核；正确性由端到端逐字节门把守
/// （t=9 时与 T=3 的贪心输出必须逐字节同）。
const QSA_CHUNK_MAX_T: usize = owl_shared::config::SPEC_VERIFY_ROWS_MAX - 1;

/// **FP8 KV：按 cell 分块的 decode 注意力（T ≤ 8）**（2026-12-08）。
///
/// 与 int8 版同构：一 block 64 cells，一次 K/V 读供 G 个头；T=1 专用。
/// 池叶是 U32 扁平字节账（1 B/elem），e4m3 语义由 POOL 承担。
/// 纯算子基准见 `qsa_chunk_attn_fp8_bench`。
#[allow(clippy::too_many_arguments)]
pub fn sparse_attention_paged_fp8_chunk(
    q: &TensorOps,
    k: &TensorOps,
    v: &TensorOps,
    gate: &TensorOps,
    selection: &TensorOps,
    valid: &TensorOps,
    block_table: &TensorOps,
    token_to_req: &TensorOps,
    t: usize,
    hq: usize,
    hkv: usize,
    d: usize,
    w: usize,
    page: usize,
    max_pages: usize,
) -> TensorOps {
    let bad = |m: String| TensorOps::poisoned(Dtype::F16, vec![t, hq, d], m);
    if t == 0 || !hq.is_multiple_of(hkv) || hq / hkv > 8 || d != 256 || w == 0 {
        return bad(format!(
            "QSA fp8 chunk 几何非法：T={t}（接 1..=8）Hq={hq} Hkv={hkv} D={d} W={w}"
        ));
    }
    let page_bytes = hkv * d * page;
    for (name, x) in [("k", k), ("v", v)] {
        if x.dtype != Dtype::U32 || x.shape().len() != 1 {
            return bad(format!(
                "QSA fp8 chunk: {name} 必须是 U32 字节叶，得到 {:?} {:?}",
                x.dtype,
                x.shape()
            ));
        }
        let bytes = numel(x) * 4;
        if bytes == 0 || !bytes.is_multiple_of(page_bytes) {
            return bad(format!(
                "QSA fp8 chunk: {name} 字节数 {bytes} 不是页几何 {page_bytes} 的整数倍"
            ));
        }
    }
    if numel(k) != numel(v) {
        return bad(format!(
            "QSA fp8 chunk: k/v 池大小不等 {} vs {}",
            numel(k),
            numel(v)
        ));
    }
    let g = hq / hkv;
    let n_chunks = w.div_ceil(64);
    let part = TensorOps::call(SemanticKernel::QsaAttnChunkFp8)
        .arg(q)
        .arg(k)
        .arg(v)
        .arg(selection)
        .arg(valid)
        .arg(block_table)
        .arg(token_to_req)
        .arg_i32(t as i32)
        .arg_i32(hq as i32)
        .arg_i32(hkv as i32)
        .arg_i32(d as i32)
        .arg_i32(w as i32)
        .arg_i32(page as i32)
        .arg_i32(max_pages as i32)
        .arg_i32(n_chunks as i32)
        .with_shape(Dtype::F32, vec![t * n_chunks * hkv * g * (d + 2)]);
    TensorOps::call(SemanticKernel::QsaAttnMergeInt8)
        .arg(&part)
        .arg(gate)
        .arg_i32(t as i32)
        .arg_i32(hq as i32)
        .arg_i32(hkv as i32)
        .arg_i32(d as i32)
        .arg_i32(n_chunks as i32)
        // fp8 chunk 档也走同一个 merge 核：gate 紧排（打包/直读档只在 int8 chunk 上接）
        .arg_i32(d as i32)
        .arg_i32(0)
        .arg_i32(0) // gtok_stride = 0（单级寻址）
        .with_shape(Dtype::F16, vec![t, hq, d])
}

/// **INT8 decode 跨 CTA split-K**（2026-12-08；并入 bitexact 工作区的核）。
///
/// 形态：score CTA = (T, Hkv, splits) 写 `part[splits,T,Hkv,G,D+2]`（末两列
/// = m, l），再由 merge CTA（(T,Hkv)）合并 + gate + 写 out。对比现有 warp 核
/// 的 `grid=(T, Hq/8)`：Qwen4 decode（T=1, Hq=16, Hkv=2, G=8）从 **2 个 CTA**
/// 提到 **2×splits**（splits=8 ⇒ 16 CTA），直接打掉「只有 2 个 SM 在跑」的瓶颈。
///
/// smem = `G·ceil(W/splits) + 2·G·D + 9G` 个 f32（driver 会硬拒 >48 KiB）
/// ⇒ Qwen4 档（G=8）**必须 splits≥2**（splits=1 需 82 KiB）。
#[allow(clippy::too_many_arguments)]
pub fn sparse_attention_paged_int8_splitk(
    q: &TensorOps,
    k: &TensorOps,
    kscale: &TensorOps,
    v: &TensorOps,
    vscale: &TensorOps,
    gate: &TensorOps,
    selection: &TensorOps,
    valid: &TensorOps,
    block_table: &TensorOps,
    token_to_req: &TensorOps,
    dep: &TensorOps,
    t: usize,
    hq: usize,
    hkv: usize,
    d: usize,
    w: usize,
    page: usize,
    max_pages: usize,
    splits: usize,
) -> TensorOps {
    let bad = |m: String| TensorOps::poisoned(Dtype::F16, vec![t, hq, d], m);
    if t == 0 || hq == 0 || hkv == 0 || d != 256 || splits == 0 {
        return bad(format!(
            "QSA int8 splitk: 几何非法 T={t} Hq={hq} Hkv={hkv} D={d} splits={splits}"
        ));
    }
    let g = hq / hkv;
    let stride = d + 2;
    let part = TensorOps::call(SemanticKernel::QsaSparseAttentionPagedInt8Split)
        .arg(q)
        .arg(k)
        .arg(kscale)
        .arg(v)
        .arg(vscale)
        .arg(gate)
        .arg(selection)
        .arg(valid)
        .arg(block_table)
        .arg(token_to_req)
        .arg(dep)
        .arg_i32(t as i32)
        .arg_i32(hq as i32)
        .arg_i32(hkv as i32)
        .arg_i32(d as i32)
        .arg_i32(w as i32)
        .arg_i32(page as i32)
        .arg_i32(max_pages as i32)
        .arg_i32(splits as i32)
        .with_shape(Dtype::F32, vec![splits * t * hkv * g * stride]); // rank 1（ops 表声明）
    TensorOps::call(SemanticKernel::QsaSparseAttentionPagedInt8Merge)
        .arg(&part)
        .arg(gate)
        .arg_i32(t as i32)
        .arg_i32(hq as i32)
        .arg_i32(hkv as i32)
        .arg_i32(d as i32)
        .arg_i32(splits as i32)
        .with_shape(Dtype::F16, vec![t, hq, d])
}

/// **FP8 池档**（2026-12-06；40 系主档 = 4080 SUPER / Ada）。
///
/// 池叶是 **U32 扁平字节账**（`StatePool::kv_caches` 的 fp8 分支：
/// `bytes/4` 字，1 B/elem），e4m3 语义由 `POOL` 声明承担；**无 scale**
/// （写者 `owl_reshape_and_cache_fp8kv` 是 SATFINITE 直接转换）。
/// 语义与 [`sparse_attention_paged`] 逐字一致。
#[allow(clippy::too_many_arguments)]
pub fn sparse_attention_paged_fp8(
    q: &TensorOps,
    k: &TensorOps,
    v: &TensorOps,
    gate: &TensorOps,
    selection: &TensorOps,
    valid: &TensorOps,
    block_table: &TensorOps,
    token_to_req: &TensorOps,
    dep: &TensorOps,
    t: usize,
    hq: usize,
    hkv: usize,
    d: usize,
    w: usize,
    page: usize,
) -> TensorOps {
    let bad = |detail: String| TensorOps::poisoned(Dtype::F16, vec![t, hq, d], detail);
    let bs = block_table.shape();
    if q.shape() != [t, hq, d]
        || gate.shape() != [t, hq, d]
        || selection.shape() != [t, w]
        || valid.shape() != [t]
        || token_to_req.shape() != [t]
        || dep.shape().iter().product::<usize>() == 0
        || bs.len() != 2
    {
        return bad(format!(
            "QSA paged attention fp8: q {:?} gate {:?} sel {:?} valid {:?} bt {:?} t2r {:?}",
            q.shape(),
            gate.shape(),
            selection.shape(),
            valid.shape(),
            bs,
            token_to_req.shape()
        ));
    }
    if page == 0 || hkv == 0 || d == 0 {
        return bad(format!(
            "QSA paged attention fp8: page={page} hkv={hkv} d={d}"
        ));
    }
    let page_bytes = hkv * d * page; // 每页每层 K/V 的字节数（1 B/elem）
    for (name, x) in [("k", k), ("v", v)] {
        if x.dtype != Dtype::U32 || x.shape().len() != 1 {
            return bad(format!(
                "QSA paged attention fp8: {name} 必须是扁平 U32 字节叶，得到 {:?} {:?}",
                x.dtype,
                x.shape()
            ));
        }
        let bytes = numel(x) * 4;
        if bytes == 0 || !bytes.is_multiple_of(page_bytes) {
            return bad(format!(
                "QSA paged attention fp8: {name} 字节数 {bytes} 不是页几何 {page_bytes} 的整数倍"
            ));
        }
    }
    if numel(k) != numel(v) {
        return bad(format!(
            "QSA paged attention fp8: k/v 池大小不等 {} vs {}",
            numel(k),
            numel(v)
        ));
    }
    if q.dtype != Dtype::F16
        || gate.dtype != Dtype::F16
        || selection.dtype != Dtype::U32
        || valid.dtype != Dtype::U32
        || block_table.dtype != Dtype::F32
        || token_to_req.dtype != Dtype::U32
        || dep.dtype != Dtype::U32
    {
        return bad("QSA paged attention fp8: dtype 组合不合法".into());
    }
    TensorOps::call(SemanticKernel::QsaSparseAttentionPagedFp8)
        .arg(q)
        .arg(k)
        .arg(v)
        .arg(gate)
        .arg(selection)
        .arg(valid)
        .arg(block_table)
        .arg(token_to_req)
        .arg(dep)
        .arg_i32(t as i32)
        .arg_i32(hq as i32)
        .arg_i32(hkv as i32)
        .arg_i32(d as i32)
        .arg_i32(w as i32)
        .arg_i32(page as i32)
        .arg_i32(bs[1] as i32)
        .with_shape(Dtype::F16, vec![t, hq, d])
}

/// **FP8 prefill 张量核档**（2026-12-15 接线；`cu/attn/qsa_prefill_attn_mma_fp8.cu`）。
///
/// 与 [`sparse_attention_paged_fp8`] **同 ABI/同语义**（warp 档 = 现役），
/// 只换成 `mma.m16n8k16` 的 prefill 张量核版（W13 已把 bank 冲突清完：
/// 生产设备账 92.19 → 38.03 ms）。核体把 Qwen4 生产几何烘成 constexpr
/// （HQ=16 / KVH=2 / D=256）⇒ 调用方必须按该形状门选臂。
///
/// 存在的理由（nsys）：MTP **catch-up**（草稿链 prefill）走的就是 fp8 warp 档，
/// T=2048 时 grid 只有 (1, Hq/8)=2 个 CTA ⇒ 实测 **20 ms/chunk**，
/// 占整请求 24%。本档把同一段压到 ~1/4。
#[allow(clippy::too_many_arguments)]
pub fn sparse_attention_paged_fp8_mma(
    q: &TensorOps,
    k: &TensorOps,
    v: &TensorOps,
    gate: &TensorOps,
    selection: &TensorOps,
    valid: &TensorOps,
    block_table: &TensorOps,
    token_to_req: &TensorOps,
    dep: &TensorOps,
    t: usize,
    hq: usize,
    hkv: usize,
    d: usize,
    w: usize,
    page: usize,
) -> TensorOps {
    TensorOps::call(SemanticKernel::QsaPrefillAttnFp8Mma)
        .arg(q)
        .arg(k)
        .arg(v)
        .arg(gate)
        .arg(selection)
        .arg(valid)
        .arg(block_table)
        .arg(token_to_req)
        .arg(dep)
        .arg_i32(t as i32)
        .arg_i32(hq as i32)
        .arg_i32(hkv as i32)
        .arg_i32(d as i32)
        .arg_i32(w as i32)
        .arg_i32(page as i32)
        .arg_i32(block_table.shape().get(1).copied().unwrap_or(0) as i32)
        .aux(&[t, hq, hkv, d, w])
        .with_shape(Dtype::F16, vec![t, hq, d])
}

/// **档位派发单点**：按池实况（`env.kv.quant` + scale 面在场性）选 QSA 臂。
///
/// 为什么不在调用方 `match`：QSA 的臂选择与池叶形态（f16 classic 视图 /
/// int8 扁平叶）成对出现，散在层里迟早漏一支。fp8 档（40 系线）留显式
/// 毒化口，接入时只改这里。
#[allow(clippy::too_many_arguments)]
pub fn sparse_attention_paged_auto(
    quant: KvQuant,
    int8: Option<&KvInt8Planes>,
    q: &TensorOps,
    k: &TensorOps,
    v: &TensorOps,
    gate: &TensorOps,
    selection: &TensorOps,
    valid: &TensorOps,
    block_table: &TensorOps,
    token_to_req: &TensorOps,
    dep: &TensorOps,
    t: usize,
    hq: usize,
    hkv: usize,
    d: usize,
    w: usize,
    budget: usize,
    page: usize,
    // **gate 打包/直读**（2026-12-14）：Some((token 跨距, 行跨距, 列偏移)) ⇒ gate
    // 直读打包 `q_raw`（token 跨距 0）或合并 qkv 输出（token 跨距 = 合并全宽），
    // 省掉调用方一发 `narrow_strided`。只有 chunk int8 档支持（别的臂按紧排读）。
    gate_packed: Option<(usize, usize, usize)>,
) -> TensorOps {
    if gate_packed.is_some() && !chunk_eligible(quant, t, hq, hkv, d) {
        return TensorOps::poisoned(
            Dtype::F16,
            vec![t, hq, d],
            String::from("gate_packed 只接 chunk int8 档（判据 chunk_eligible）"),
        );
    }
    match quant {
        KvQuant::None => {
            if k.dtype != Dtype::F16 || v.dtype != Dtype::F16 {
                return TensorOps::poisoned(
                    Dtype::F16,
                    vec![t, hq, d],
                    format!(
                        "QSA paged attention: f16 档池叶必须是 F16，得到 {:?}/{:?}",
                        k.dtype, v.dtype
                    ),
                );
            }
            sparse_attention_paged(
                q,
                k,
                v,
                gate,
                selection,
                valid,
                block_table,
                token_to_req,
                dep,
                t,
                hq,
                hkv,
                d,
                w,
                budget,
            )
        }
        KvQuant::Int8 => match int8 {
            // **decode（T ≤ 8）走跨 CTA split-K**（2026-12-08）：现有 warp 核
            // grid=(T, Hq/8) 在 Qwen4 decode 只有 2 个 CTA（82 SM 用 2 个）；
            // split 档 grid=(T,Hkv,splits) ⇒ splits=8 时 16 个 CTA。
            // smem 门：G·ceil(W/splits)+2·G·D+9G ≤ 48 KiB（driver 硬拒）。
            // ⚠️ **只接 G=4（27B 几何）**：并入的 split/merge 在这个会话里
            // 对 Qwen4（G=8）实测输出损坏（"The!!!!…"，与 `max_pages` 无关——
            // 修正后仍坏），且 **本形状无收益**（81~83 vs 80~82 t/s：vis≈100
            // 时 16 个 CTA×12 item 反而不如 2 个 CTA×100 item）。
            // ⇒ 条件钉 G==4，Qwen4 走原 warp 核；split-K 的真正价值在长 selection。
            // **T=1 decode 走按 cell 分块的核**（2026-12-08）：一次 K/V 供 G 头，
            // vis 128→2048 恒定 68 µs（warp 核 95→191）。多行/prefill 仍走 warp 核。
            Some(planes) if t <= QSA_CHUNK_MAX_T && hq.is_multiple_of(hkv) && hq / hkv <= 8 && d == 256 => {
                sparse_attention_paged_int8_chunk(
                    q,
                    k,
                    &planes.k_scale,
                    v,
                    &planes.v_scale,
                    gate,
                    // 紧排 = (0, d, 0)；打包/直读档由调用点经 `gate_packed` 传
                    // (tok_stride, 2·d, d) ⇒ 省一发 narrow（q_raw 也不必物化）。
                    gate_packed.map(|(t, _, _)| t).unwrap_or(0),
                    gate_packed.map(|(_, a, _)| a).unwrap_or(d),
                    gate_packed.map(|(_, _, b)| b).unwrap_or(0),
                    selection,
                    valid,
                    block_table,
                    token_to_req,
                    t,
                    hq,
                    hkv,
                    d,
                    w,
                    page,
                    block_table.shape().get(1).copied().unwrap_or(0),
                )
            }
            Some(planes) if t <= 8 && hq.is_multiple_of(hkv) && hq / hkv == 4 => {
                let g = hq / hkv;
                let splits = 8usize;
                let chunk = w.div_ceil(splits);
                let smem_f32 = g * chunk + 2 * g * d + 9 * g;
                if smem_f32 * 4 <= 48 * 1024 {
                    return sparse_attention_paged_int8_splitk(
                        q,
                        k,
                        &planes.k_scale,
                        v,
                        &planes.v_scale,
                        gate,
                        selection,
                        valid,
                        block_table,
                        token_to_req,
                        dep,
                        t,
                        hq,
                        hkv,
                        d,
                        w,
                        page,
                        // ⚠️ max_pages = block_table 的**第二维**（[requests, max_pages]）；
                        // 传成 shape[0] 会让页表寻址整片错位（实测输出退化成 "The!!!!…"）。
                        block_table.shape().get(1).copied().unwrap_or(0),
                        splits,
                    );
                }
                sparse_attention_paged_int8(
                    q,
                    k,
                    &planes.k_scale,
                    v,
                    &planes.v_scale,
                    gate,
                    selection,
                    valid,
                    block_table,
                    token_to_req,
                    dep,
                    t,
                    hq,
                    hkv,
                    d,
                    w,
                    page,
                )
            }
            // **prefill 张量核版**（2026-12-09）：T>8 且生产几何
            // （Hq16/Hkv2/D256）时走 `mma.m16n8k16` 版；其余（含所有非生产
            // 几何）回落标量 warp 核。同 ABI ⇒ 只换语义算子 id。
            // 台子 `qsa_int8_attn_bench`：W=1024 时 5.17 → 3.74 ms（1.38×）。
            Some(planes) if t > 8 && hq == 16 && hkv == 2 && d == 256 => {
                // **Strata i8v3 结构档**（2026-12-12 B 线移植，2026-12-14 接线）：
                // grid=(T,Hkv)/128 线程、每 warp 独占 64 维、cp.async 双缓冲、CH=32；
                // ABI 与 s8 档**完全一致** ⇒ 只换语义算子 id。8k prefill 实测
                // 4705~4752 vs s8 档 3948（+19~20%，其中 attention 段 −69%）。
                // 数值：score 仍是 owl 的单次 int8 MMA（Q 量化同式），PV 用 P 三字节
                // 拆分 + V int8 原样 —— 由 `qsa_sparse_attention_probe` 的 i8v3 臂
                // （CPU 对拍）与逐请求金标把守。
                TensorOps::call(SemanticKernel::QsaPrefillAttnStrataI8V3)
                    .arg(q)
                    .arg(k)
                    .arg(&planes.k_scale)
                    .arg(v)
                    .arg(&planes.v_scale)
                    .arg(gate)
                    .arg(selection)
                    .arg(valid)
                    .arg(block_table)
                    .arg(token_to_req)
                    .arg(dep)
                    .arg_i32(t as i32)
                    .arg_i32(hq as i32)
                    .arg_i32(hkv as i32)
                    .arg_i32(d as i32)
                    .arg_i32(w as i32)
                    .arg_i32(page as i32)
                    // ⚠️ max_pages = block_table 的**第二维**（别用 shape[0]：
                    // 那会让页表寻址整片错位 —— 旧 splitk 臂踩过同一坑）
                    .arg_i32(block_table.shape().get(1).copied().unwrap_or(0) as i32)
                    .aux(&[t, hq, hkv, d, w])
                    .with_shape(Dtype::F16, vec![t, hq, d])
            }
            Some(planes) => sparse_attention_paged_int8(
                q,
                k,
                &planes.k_scale,
                v,
                &planes.v_scale,
                gate,
                selection,
                valid,
                block_table,
                token_to_req,
                dep,
                t,
                hq,
                hkv,
                d,
                w,
                page,
            ),
            None => TensorOps::poisoned(
                Dtype::F16,
                vec![t, hq, d],
                "QSA paged attention: int8 档缺 scale 平面（池未按 int8 建）".to_string(),
            ),
        },
        KvQuant::Fp8E4M3 => {
            if t <= 8 && d == 256 && hq.is_multiple_of(hkv) && hq / hkv <= 8 {
                return sparse_attention_paged_fp8_chunk(
                    q,
                    k,
                    v,
                    gate,
                    selection,
                    valid,
                    block_table,
                    token_to_req,
                    t,
                    hq,
                    hkv,
                    d,
                    w,
                    page,
                    block_table.shape().get(1).copied().unwrap_or(0),
                );
            }
            // **prefill 张量核档**（2026-12-15）：T>8 且 Qwen4 生产几何
            // （HQ16/KVH2/D256，核体把这三个数烘成 constexpr）⇒ 走 mma 版；
            // 其余（含 T=1 的纯 decode）保持 warp 档。同语义、同 ABI，
            // 数值差 = 累加序 + mma 的 f16 中间精度（台子判据 3e-3）。
            if t > 8 && hq == 16 && hkv == 2 && d == 256 {
                return sparse_attention_paged_fp8_mma(
                    q,
                    k,
                    v,
                    gate,
                    selection,
                    valid,
                    block_table,
                    token_to_req,
                    dep,
                    t,
                    hq,
                    hkv,
                    d,
                    w,
                    page,
                );
            }
            sparse_attention_paged_fp8(
                q,
                k,
                v,
                gate,
                selection,
                valid,
                block_table,
                token_to_req,
                dep,
                t,
                hq,
                hkv,
                d,
                w,
                page,
            )
        }
        other => TensorOps::poisoned(
            Dtype::F16,
            vec![t, hq, d],
            format!("QSA paged attention: 主 KV 档 {other:?} 未接入 QSA"),
        ),
    }
}

#[cfg(test)]
mod paged_tests {
    use super::*;

    #[test]
    fn paged_select_declares_outputs() {
        let (t, hq, d, blocks, states) = (2usize, 2usize, 128usize, 4usize, 8usize);
        let q = TensorOps::zeros(Dtype::F16, vec![t, hq, d]);
        let kc = TensorOps::zeros(Dtype::F16, vec![blocks, states, 1, d]);
        let bt = TensorOps::zeros(Dtype::U32, vec![1, 4]);
        let t2r = TensorOps::zeros(Dtype::U32, vec![t]);
        let vis = TensorOps::zeros(Dtype::U32, vec![t]);
        let pos = TensorOps::zeros(Dtype::U32, vec![t]);
        let (sel, valid) = indexer_select_paged(
            &q,
            &kc,
            &bt,
            &t2r,
            &vis,
            &pos,
            t,
            blocks * states,
            hq,
            d,
            4,
            4,
            None,
        );
        assert_eq!(sel.shape(), [t, 7]);
        assert_eq!(valid.shape(), [t]);
        assert!(!sel.is_poisoned());
        assert!(!valid.is_poisoned());
    }

    #[test]
    fn paged_attention_declares_output() {
        let (t, hq, hkv, d, page, nb, w) =
            (2usize, 4usize, 2usize, 256usize, 4usize, 4usize, 7usize);
        let q = TensorOps::zeros(Dtype::F16, vec![t, hq, d]);
        let k = TensorOps::zeros(Dtype::F16, vec![nb, hkv, d, page, 1]);
        let v = TensorOps::zeros(Dtype::F16, vec![nb, hkv, d, page]);
        let gate = TensorOps::zeros(Dtype::F16, vec![t, hq, d]);
        let sel = TensorOps::zeros(Dtype::U32, vec![t, w]);
        let valid = TensorOps::zeros(Dtype::U32, vec![t]);
        let bt = TensorOps::zeros(Dtype::F32, vec![1, 4]);
        let t2r = TensorOps::zeros(Dtype::U32, vec![t]);
        let dep = TensorOps::zeros(Dtype::U32, vec![1]);
        let out = sparse_attention_paged(
            &q, &k, &v, &gate, &sel, &valid, &bt, &t2r, &dep, t, hq, hkv, d, w, 4,
        );
        assert_eq!(out.shape(), [t, hq, d]);
        assert!(!out.is_poisoned());
    }
}

/// 投机 verify 的 QSA carry 候选（算「接受前 n 行」的 carry，n=1..T）。
/// 主 `carry` 只读不写；写 `carry_cand`（t_in scratch）+ `carry_len_cand`（dst）。
#[allow(clippy::too_many_arguments)]
pub fn spec_carry_candidates(
    k: &TensorOps,
    carry_in: &TensorOps,
    carry_len_in: &TensorOps,
    seq_base: &TensorOps,
    dep: &TensorOps,
    carry_cand: &TensorOps,
    carry_len_cand: &TensorOps,
    t: usize,
    d: usize,
) -> TensorOps {
    let cshape = carry_in.shape();
    let bad = |detail: String| {
        TensorOps::poisoned(
            Dtype::U32,
            vec![crate::layers::qwen4::qsa::QSA_SPEC_CARRY_ROWS, 1],
            detail,
        )
    };
    if cshape.len() != 3 || cshape[1] != 3 || cshape[2] != d {
        return bad(format!(
            "QSA spec carry candidates: carry {:?} 必须是 [S,3,{d}]",
            cshape
        ));
    }
    let s = cshape[0];
    let want_cand = [crate::layers::qwen4::qsa::QSA_SPEC_CARRY_ROWS, s, 3, d];
    if k.shape() != [t, d]
        || k.dtype != Dtype::F16
        || carry_in.dtype != Dtype::F16
        || carry_len_in.shape() != [s]
        || carry_len_in.dtype != Dtype::U32
        || seq_base.shape() != [s]
        || seq_base.dtype != Dtype::U32
        || dep.shape().iter().product::<usize>() == 0
        || carry_cand.shape() != want_cand
        || carry_cand.dtype != Dtype::F16
        || carry_len_cand.shape() != [crate::layers::qwen4::qsa::QSA_SPEC_CARRY_ROWS, s]
        || carry_len_cand.dtype != Dtype::U32
    {
        return bad(format!(
            "QSA spec carry candidates: 形状/dtype 不匹配 k={:?} carry={:?} len={:?} base={:?} cand={:?} cand_len={:?}",
            k.shape(),
            carry_in.shape(),
            carry_len_in.shape(),
            seq_base.shape(),
            carry_cand.shape(),
            carry_len_cand.shape()
        ));
    }
    TensorOps::call_dst(carry_len_cand, SemanticKernel::QsaSpecCarryCandidates)
        .arg(k)
        .arg(carry_in)
        .arg(carry_len_in)
        .arg(seq_base)
        .arg(dep)
        .arg_i32(s as i32)
        .arg_i32(d as i32)
        .arg_i32(t as i32)
        .arg(carry_cand)
        .with_shape(
            Dtype::U32,
            vec![crate::layers::qwen4::qsa::QSA_SPEC_CARRY_ROWS, s],
        )
}
