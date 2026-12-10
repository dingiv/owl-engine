//! **Qwen4-MTP 草稿步的图档**（`t ≤ 2`）：填小表 → 一次回放 → 读 `tok`。
//!
//! 与 eager 路（`forward::draft_steps`）**逐位同源**：同一套算子声明，
//! 差别只有"主机价摊平"。图的 `t` 槽按行数捕获，`res_hc`/`tok` 是持久输出槽。

use owl_iface::contract::{Bytes, DeviceClient, ModelError};
use owl_models::TensorOps;

use super::forward::{DraftStep, Qwen4DraftIo, draft_steps};
use crate::Result;

impl<D: DeviceClient> crate::running::Engine<D> {
    /// **草稿步的图档**（`t ≤ 2`；W20 §38.10）：填小表 → 一次回放 → 读 `tok`。
    ///
    /// `h_src` + `h_off_bytes` = 种子的**原始块与字节偏移**（图槽是 f16 定宽，
    /// 用 D2D 拷贝而不是 H2D：种子本来就在显存里）。
    ///
    /// 与 eager 路**逐位同源**（同一套算子声明），差别只有"主机价摊平"。
    pub(super) async fn qwen4_mtp_graph_step(
        &mut self,
        io: &Qwen4DraftIo,
        h_src: &Bytes,
        h_off_bytes: usize,
        ids: &[u32],
        base: usize,
    ) -> Result<(Vec<u32>, Bytes)> {
        self.qwen4_mtp_graph_launch(io, h_src, h_off_bytes, ids, base)
            .await?;
        self.qwen4_mtp_graph_read().await
    }

    /// **只发射不收割**（与 fold 的 host 段重叠；Qwen35 的 ⑦-a 同款）。
    ///
    /// 收摊由 [`Self::qwen4_mtp_graph_read`] 做（读 `tok` 槽 = 一次 D2H 同步）。
    ///
    /// ⚠️ **不要**把收割挪到 fold 之后：同一条 COMPUTE 流上 D2H 排在 fold 的
    /// 发射之后 ⇒ 等的是 fold 的 GPU 时长（实测 read 1.05 → 1.21 ms，反而更贵）。
    /// 真要藏这段得用 side stream + event（`DeviceClient` 没有该接口）。
    pub(super) async fn qwen4_mtp_graph_launch(
        &mut self,
        io: &Qwen4DraftIo,
        h_src: &Bytes,
        h_off_bytes: usize,
        ids: &[u32],
        base: usize,
    ) -> Result<()> {
        let t = ids.len();
        let page = io.page;
        let last_pos = base + t - 1;
        let nb = self.device.pool_nb();
        if io.bt.len() > nb {
            return Err(ModelError::EngineInvariant {
                what: format!("Qwen4 MTP 图步: 页链 {} 页 > 池宽 {nb}", io.bt.len()),
            });
        }
        // 页表按**池宽**补齐（图槽定宽；`build_metadata` 只读有效页）
        let mut flat = vec![0u32; nb];
        flat[..io.bt.len()].copy_from_slice(&io.bt);
        let meta = crate::exec::qsa::qsa_step_host(
            io.qcfg,
            &[last_pos + 1],
            &[0, t],
            &[flat.as_slice()],
            io.gmax,
            Some(t),
        )?;
        let u32f = |v: &[u32]| v.iter().map(|&x| f32::from_bits(x)).collect::<Vec<f32>>();
        let tok_x: Vec<f32> = ids.iter().map(|&v| v as f32).collect();
        let pos_x: Vec<f32> = (0..t).map(|i| (base + i) as f32).collect();
        let slot_at = |p: usize| (flat[p / page] * page as u32 + (p % page) as u32) as f32;
        let slots_x: Vec<f32> = (0..t).map(|i| slot_at(base + i)).collect();
        let lens_x: Vec<f32> = (0..t).map(|i| (base + i + 1) as f32).collect();
        let bt_f32: Vec<f32> = flat.iter().map(|&b| b as f32).collect();
        let fills: Vec<(&str, Vec<f32>)> = vec![
            ("tok_ext", tok_x),
            ("pos_ext", pos_x),
            ("slots_ext", slots_x),
            ("lens_ext", lens_x),
            ("qsa_t2r", u32f(&meta.t2r)),
            ("qsa_lpos", u32f(&meta.lpos)),
            ("qsa_vis", u32f(&meta.vis)),
            ("qsa_wseq", u32f(&meta.wseq)),
            ("qsa_wgroup", u32f(&meta.wgroup)),
            ("qsa_wslot", u32f(&meta.wslot)),
            ("qsa_wpos", meta.wpos.clone()),
            ("qsa_base", u32f(&meta.base)),
            ("qsa_qstart", u32f(&meta.qstart)),
            ("qsa_bt_u32", u32f(&meta.bt)),
            ("qsa_bt_f32", bt_f32),
        ];
        let refs: Vec<(&str, &[f32])> =
            fills.iter().map(|(n, v)| (*n, v.as_slice())).collect();
        let cols = io.cols;
        let nbytes = t * cols * 2;
        let g = self
            .device
            .dev
            .graphs
            .qwen4_mtp_step_mut(t)
            .ok_or_else(|| ModelError::EngineInvariant {
                what: format!("Qwen4 MTP 图步: t={t} 图缺席（应当在调用前判过）"),
            })?;
        let dst = g
            .input_block("h")
            .ok_or_else(|| ModelError::EngineInvariant {
                what: "Qwen4 MTP 图步: 槽 h 缺席".into(),
            })?;
        g.face_mut()
            .copy_block_at(h_src, h_off_bytes, &dst, 0, nbytes)
            .await
            .map_err(|e| {
                ModelError::EngineInvariant {
                    what: format!("Qwen4 MTP 图步: 种子拷贝失败（src 块 {} B, off {h_off_bytes}, 要 {nbytes} B）: {e}", h_src.len * 2),
                }
            })?;
        let ts_ev = std::time::Instant::now();
        g.step(&refs).await?;
        crate::exec::mrec("spec.qwen4mtp.eval", ts_ev.elapsed());
        // 记下"有待收割的草稿步"（消费点 = `qwen4_mtp_graph_read`）
        self.device.dev.spec_rt.qwen4_mtp_pending = t;
        Ok(())
    }

    /// **收割**：读图输出 `tok`（一次 D2H；`None` = 没有待收割的步）。
    pub(super) async fn qwen4_mtp_graph_read(&mut self) -> Result<(Vec<u32>, Bytes)> {
        let t = self.device.dev.spec_rt.qwen4_mtp_pending;
        if t == 0 {
            return Err(ModelError::EngineInvariant {
                what: "Qwen4 MTP: 无待收割的草稿步（发射面漏跑？）".into(),
            });
        }
        let ts_rd = std::time::Instant::now();
        let pick = self.device.dev.graphs.qwen4_head_pick.clone();
        let (out, res) = {
            let g = self
                .device
                .dev
                .graphs
                .qwen4_mtp_step_mut(t)
                .ok_or_else(|| ModelError::EngineInvariant {
                    what: format!("Qwen4 MTP: t={t} 图缺席（收割面）"),
                })?;
            // ⚠️ `res_hc` 是**图输出槽**（持久块，跨回放有效）⇒ 调用方只读不 free。
            let res = g
                .output_block("res_hc")
                .ok_or_else(|| ModelError::EngineInvariant {
                    what: "Qwen4 MTP 图步: res_hc 槽缺席".into(),
                })?;
            (g.read_output_f32("tok").await?, res)
        };
        crate::exec::mrec("spec.qwen4mtp.read", ts_rd.elapsed());
        self.device.dev.spec_rt.qwen4_mtp_pending = 0;
        if out.is_empty() {
            return Err(ModelError::EngineInvariant {
                what: "Qwen4 MTP 图步: tok 槽为空".into(),
            });
        }
        let idx = out[0] as u32;
        // 图输出的是**子集下标** ⇒ host 映回 token id
        let tok = match pick.as_ref() {
            Some(pick) => *pick
                .row_to_id()
                .get(idx as usize)
                .ok_or_else(|| ModelError::EngineInvariant {
                    what: format!(
                        "Qwen4 MTP 图步: 子集下标 {idx} 越界（{} 行）",
                        pick.row_to_id().len()
                    ),
                })?,
            None => idx,
        };
        Ok((vec![tok], res))
    }

    /// 转调公共体（Engine 侧的 face 在 `graphs.session`）。
    pub(super) async fn qwen4_mtp_steps(
        &mut self,
        st: &DraftStep<'_>,
        io: &Qwen4DraftIo,
        h: &TensorOps,
        ids: &[u32],
        base: usize,
    ) -> Result<(Vec<u32>, Bytes)> {
        let pick = self.device.dev.graphs.qwen4_head_pick.as_ref();
        draft_steps(
            self.device.dev.graphs.session.face_mut(),
            st,
            io,
            pick,
            h,
            ids,
            base,
            true,
        )
        .await
    }
}
