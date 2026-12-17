//! E5 投机解码公共件(Drafter 域;施工方案 §2.1)。
//!
//! M4 落地:fold 树构建(§四.4 v2)—— 部分接受后从快照态重放已接受
//! 前缀,**零整模前向**(复用现役 prefill 核消费 verify 图的 GDN 记录)。

use crate::contract::{Dtype, ModelError};
use crate::layers::qwen35::gdn::{fold_layer, recurrence_varlen4, GdnBuffers, GdnRec4};
use crate::model::Model;
use crate::tensor::TensorOps;

/// 每层记录数（conv 打包一件 + 递推五件;gdn.rs tap 推入序）
/// [0] = q|k|v 打包行（行跨距 = 2K+V）
/// [1..3] = q_n / k_n / v_c ; [4..6] = g / beta
/// **2026-12-15**：8 → 6（三件 q/k/v raw 合并成一件打包行 —— verify 图每层
/// 省 3 发 `narrow_strided`，`conv_replay3` 按 xs/xo_* 直读）。
/// 数值**单一产地** = `owl_shared::config::SPEC_FOLD_RECORDS_PER_LAYER`。
pub const REC_PER_LAYER: usize = owl_shared::config::SPEC_FOLD_RECORDS_PER_LAYER;

/// fold 树(E5-M4):遍历模型的 GDN 层,按 verify 图 tap 记录重放
/// 已接受前缀 m+1 行(行 0 = anchor,行 1..=m = 已接受草稿)。
///
/// - `rec`:记录平铺(6 × n_gdn;引擎侧 = verify 图输出块的 of_block
///   前缀视图,形状 [m+1, ·]);
/// - `gdns`:会话 GDN 状态块组叶子(restore 批量通道已回 state@F-1);
/// - 返回 = 4 × n_gdn 个副作用根(conv ×3 + 递推;multi-root eval
///   消费,状态原地推进 → state@F+m)。
#[allow(clippy::too_many_arguments)]
pub fn fold_tree(
    model: &Model,
    rec: &[TensorOps],
    // **读态**（2026-11-27）：fold 从 spec 快照读、写主池 ⇒ 两份 state 可不同。
    gdns_in: &[GdnBuffers],
    // **写态**；与 `gdns_in` 同一引用 = 旧原地。
    gdns_out: &[GdnBuffers],
    slots: &TensorOps,
    cu: &TensorOps,
    slot_host: usize,
    m: usize,
    scalar: bool,
) -> Result<Vec<TensorOps>, ModelError> {
    let n_gdn = gdns_in.len();
    if gdns_out.len() != n_gdn {
        return Err(ModelError::Msg(format!(
            "fold_tree: 读态层数 {} ≠ 写态层数 {}",
            n_gdn,
            gdns_out.len()
        )));
    }
    if scalar {
        // scalar 臂的状态寻址是 host 标量 + 原地核，拆不了出态（见 gdn 层同注）。
        for (i, (a, b)) in gdns_in.iter().zip(gdns_out.iter()).enumerate() {
            if a.rec.id != b.rec.id {
                return Err(ModelError::Msg(format!(
                    "fold_tree: scalar 臂不支持出态分离（层 {i}）"
                )));
            }
        }
    }
    if rec.len() != REC_PER_LAYER * n_gdn {
        return Err(ModelError::Msg(format!(
            "fold_tree: 记录数 {} ≠ {REC_PER_LAYER} × GDN 层数 {}",
            rec.len(),
            n_gdn
        )));
    }
    let m1 = m + 1;
    let _ = m1; // cu 由调用方供给(图 = 输入槽;eager = from_host)

    // **4 层一组**（2026-12-13）：只在快路 + replay3 且各层几何一致时启用；
    // 否则逐层（行为逐字不变）。判据与 `driver::recurrence4` 同源。
    // 几何从记录形状取（`q_n [m1,nk,kd]`、`v_c [m1,nv,hv]`），不碰层私字段。
    let mut dims: Option<(usize, usize, usize, usize)> = None;
    let mut groupable = !scalar;
    let mut gchk = 0usize;
    for layer in &model.layers {
        if layer.is_full() {
            continue;
        }
        let net = layer
            .gdn_mixer()
            .ok_or_else(|| ModelError::Msg("fold_tree: GDN 层缺 mixer".into()))?;
        if !net.fold_replay3() {
            groupable = false;
        }
        let qn = rec[gchk * REC_PER_LAYER + 1].shape();
        let vc = rec[gchk * REC_PER_LAYER + 3].shape();
        if qn.len() != 3 || vc.len() != 3 || qn[2] != 128 || !(vc[1] * vc[2]).is_multiple_of(32) {
            groupable = false;
        } else {
            let d = (vc[1], qn[1], qn[2], vc[2]); // (nv, nk, kd, hv)
            match dims {
                None => dims = Some(d),
                Some(x) if x != d => groupable = false,
                _ => {}
            }
        }
        gchk += 1;
    }

    let mut roots = Vec::with_capacity(4 * n_gdn);
    // 分组条目：(q_n, k_n, v_c, g, beta, state_in, state_out, out)
    type Entry = (
        TensorOps,
        TensorOps,
        TensorOps,
        TensorOps,
        TensorOps,
        TensorOps,
        TensorOps,
        TensorOps,
    );
    let mut grouped: Vec<Entry> = Vec::new();
    let mut gi = 0usize;
    for layer in &model.layers {
        if layer.is_full() {
            continue;
        }
        let net = layer
            .gdn_mixer()
            .ok_or_else(|| ModelError::Msg("fold_tree: GDN 层缺 mixer".into()))?;
        let rec = &rec[gi * REC_PER_LAYER..(gi + 1) * REC_PER_LAYER];
        let r = fold_layer(
            net,
            rec,
            &gdns_in[gi],
            &gdns_out[gi],
            slots,
            slot_host,
            cu,
            m1,
            scalar,
        );
        if groupable {
            // `fold_layer` 的末根 = 逐层递推；分组档丢弃它，只留 conv 重放根。
            for root in r.iter().take(r.len().saturating_sub(1)) {
                roots.push(root.clone());
            }
            let vc_shape = rec[3].shape();
            let out = TensorOps::uninit(Dtype::F16, vec![m1, vc_shape[1], vc_shape[2]]);
            grouped.push((
                rec[1].clone(),
                rec[2].clone(),
                rec[3].clone(),
                rec[4].clone(),
                rec[5].clone(),
                gdns_in[gi].rec.clone(),
                gdns_out[gi].rec.clone(),
                out,
            ));
        } else {
            roots.extend(r);
        }
        gi += 1;
    }
    if gi != n_gdn {
        return Err(ModelError::Msg(format!(
            "fold_tree: 模型 GDN 层数 {gi} ≠ 状态组 {n_gdn}"
        )));
    }
    if groupable {
        let (nv, nk, kd, hv) = dims
            .ok_or_else(|| ModelError::Msg("fold_tree: 分组档缺 GDN 几何（无 GDN 层？）".into()))?;
        let vd = hv; // 每 head 的 v 维（不是 nv*hv！单层核的 vd 就是这个）
        let q_scale = 1.0 / (kd as f32).sqrt();
        for chunk in grouped.chunks(4) {
            let mut four = chunk.to_vec();
            while four.len() < 4 {
                four.push(four.last().expect("chunk 非空").clone());
            }
            let g = [0usize, 1, 2, 3].map(|i| GdnRec4 {
                q: &four[i].0,
                k: &four[i].1,
                v: &four[i].2,
                g: &four[i].3,
                beta: &four[i].4,
                state: &four[i].5,
                state_out: Some(&four[i].6),
                out: &four[i].7,
            });
            roots.push(recurrence_varlen4(
                g,
                slots,
                cu,
                nv,
                nk,
                kd,
                vd,
                q_scale,
                chunk.len(),
            ));
        }
    }
    Ok(roots)
}
