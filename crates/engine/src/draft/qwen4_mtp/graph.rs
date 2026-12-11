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
        self.qwen4_mtp_graph_launch_t(io, h_src, h_off_bytes, ids.len(), Some(ids), base)
            .await
    }

    /// **只发射**（行数 `t` 显式给；`ids = None` ⇒ **不填 `tok_ext`**）。
    ///
    /// `ids = None` 是**设备侧接力**用：链步的 token 由上一步的 `tok` 输出经
    /// 一次 4 B D2D 拷进本步的 `tok_ext` 槽（见 [`Self::qwen4_mtp_chain_hop`]），
    /// host 因此不需要知道它，也不需要等排水。
    pub(super) async fn qwen4_mtp_graph_launch_t(
        &mut self,
        io: &Qwen4DraftIo,
        h_src: &Bytes,
        h_off_bytes: usize,
        t: usize,
        ids: Option<&[u32]>,
        base: usize,
    ) -> Result<()> {
        debug_assert!(t >= 1, "链步/扩步行数必须 ≥ 1");
        let ts_host = std::time::Instant::now();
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
        let pos_x: Vec<f32> = (0..t).map(|i| (base + i) as f32).collect();
        let slot_at = |p: usize| (flat[p / page] * page as u32 + (p % page) as u32) as f32;
        let slots_x: Vec<f32> = (0..t).map(|i| slot_at(base + i)).collect();
        let lens_x: Vec<f32> = (0..t).map(|i| (base + i + 1) as f32).collect();
        let bt_f32: Vec<f32> = flat.iter().map(|&b| b as f32).collect();
        let peek_on = self.device.spec_dev().boot.probes.mtp_step_peek;
        // **探针：步表向量的域面**（`[probes] mtp_step_peek`；生产恒关）。
        // 这些值会被核当成槽地址做 `slot*page*bytes` —— 越域值在设备上
        // 就是 `ILLEGAL_ADDRESS`，在 host 上就是“打印出来看一眼”的事。
        if peek_on {
            let bt_max = flat.iter().copied().max().unwrap_or(0);
            let ws_max = meta.wslot.iter().copied().max().unwrap_or(0);
            let ws_bad = meta.wslot.iter().filter(|v| **v != u32::MAX).count();
            owl_shared::log_info!(
                "mtp-step",
                "步表 t={t} base={base} nb={nb} page={page} gmax={} bt_len={} bt_max={bt_max} \
                 slots={slots_x:?} wslot_max={ws_max}(有效 {ws_bad}/{}) wpos={:?} base_v={:?} qstart={:?} comp={}",
                io.gmax,
                io.bt.len(),
                meta.wslot.len(),
                meta.wpos,
                meta.base,
                meta.qstart,
                io.qcfg.compress
            );
        }
        let mut fills: Vec<(&str, Vec<f32>)> = Vec::with_capacity(16);
        // 设备侧接力档（`ids = None`）：本步的 token 已由上一步 `tok` 经 D2D 写入
        // `tok_ext` 槽 —— 这里**不要**用 host 值覆盖它。
        if let Some(ids) = ids {
            fills.push(("tok_ext", ids.iter().map(|&v| v as f32).collect()));
        }
        fills.extend([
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
        ]);
        let refs: Vec<(&str, &[f32])> =
            fills.iter().map(|(n, v)| (*n, v.as_slice())).collect();
        let cols = io.cols;
        let nbytes = t * cols * 2;
        // 探针门已在上方取值（`g` 会可変借 `self.device`）
        let g = self
            .device
            .spec_dev_mut()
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
        // **探针：拷贝前先同步读源块头 4B**（`[probes] mtp_step_peek`；生产恒关）。
        //
        // 判据（视频越界案的必需事实，两种错因的处置完全不同）：
        // - 读**失败** ⇒ 前面的核已把流打傻（粘性错误），本次拷贝只是「票据」，
        //   该去查发射面；
        // - 读**成功** ⇒ 本次拷贝自己踩空（源/目标块的 VA 真有坏页），该去查块寿命。
        if peek_on {
            let mut peek = [0u8; 4];
            // **NaN 普查**（2026-12-16 定谳 `moe_front` 的 s_idx 塌陷 = logits 全 NaN）：
            // 种子的本行（16 KiB）在拷进 `h` 槽前先扫一遍 NaN/Inf —— 若种子带 NaN，
            // 草稿层 router logits 必然全 NaN ⇒ top-k 名次塌成 0 ⇒ 越界。
            let cols_n = io.cols.max(1);
            let mut row_buf = vec![0u8; cols_n * 2];
            let scan = g
                .face_mut()
                .dtoh_at(h_src, h_off_bytes, &mut row_buf)
                .await;
            if scan.is_ok() {
                let mut nans = 0usize;
                let mut infs = 0usize;
                for c in row_buf.chunks_exact(2) {
                    let v = half::f16::from_le_bytes([c[0], c[1]]).to_f32();
                    if v.is_nan() {
                        nans += 1;
                    } else if v.is_infinite() {
                        infs += 1;
                    }
                }
                if nans > 0 || infs > 0 {
                    owl_shared::log_warn!(
                        "mtp-step",
                        "种子行含非有限值: t={t} NaN={nans} Inf={infs} / {cols_n} 元素 \
                         (src={}, off={h_off_bytes})",
                        h_src.id
                    );
                }
            }
            let r = g.face_mut().dtoh(h_src, &mut peek).await;
            match r {
                Ok(()) => owl_shared::log_info!(
                    "mtp-step",
                    "探针 t={t} src={}({}B, off={h_off_bytes}) dst={}({}B) dtoh=ok head={:?}",
                    h_src.id,
                    h_src.len * 2,
                    dst.id,
                    dst.len * 2,
                    peek
                ),
                Err(e) => {
                    return Err(ModelError::EngineInvariant {
                        what: format!(
                            "Qwen4 MTP 图步: 拷贝**前**探针就读不动 src={}({}B, off={h_off_bytes}) \
                             dst={}({}B) —— 前面的核已炸（粘性错误）: {e}",
                            h_src.id,
                            h_src.len * 2,
                            dst.id,
                            dst.len * 2
                        ),
                    });
                }
            }
        }
        g.face_mut()
            .copy_block_at(h_src, h_off_bytes, &dst, 0, nbytes)
            .await
            .map_err(|e| {
                ModelError::EngineInvariant {
                    what: format!("Qwen4 MTP 图步: 种子拷贝失败（src 块 {} B, off {h_off_bytes}, 要 {nbytes} B）: {e}", h_src.len * 2),
                }
            })?;
        // 装填前的 host 段（页表/meta/槽向量构造）—— ctx 越大这部分越贵，先量出来
        crate::exec::mrec("spec.qwen4mtp.host", ts_host.elapsed());
        let ts_ev = std::time::Instant::now();
        g.step(&refs).await?;
        crate::exec::mrec("spec.qwen4mtp.eval", ts_ev.elapsed());
        // 记下"有待收割的草稿步"（消费点 = `qwen4_mtp_graph_read`）
        self.device.spec_dev_mut().spec_rt.qwen4_mtp_pending = t;
        Ok(())
    }

    /// **收割**：读图输出 `tok`（一次 D2H；`None` = 没有待收割的步）。
    pub(super) async fn qwen4_mtp_graph_read(&mut self) -> Result<(Vec<u32>, Bytes)> {
        let t = self.device.spec_dev_mut().spec_rt.qwen4_mtp_pending;
        if t == 0 {
            return Err(ModelError::EngineInvariant {
                what: "Qwen4 MTP: 无待收割的草稿步（发射面漏跑？）".into(),
            });
        }
        let ts_rd = std::time::Instant::now();
        let pick = self.device.spec_dev().graphs.qwen4_head_pick.clone();
        let (out, res) = {
            let g = self
                .device
                .spec_dev_mut()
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
        self.device.spec_dev_mut().spec_rt.qwen4_mtp_pending = 0;
        if out.is_empty() {
            return Err(ModelError::EngineInvariant {
                what: "Qwen4 MTP 图步: tok 槽为空".into(),
            });
        }
        // **图输出已是 token id**（2026-12-15：闭包里 `gather_table_rows` 已把
        // 子集下标换成 id）⇒ host 不再映射。`pick` 只用于断言域宽。
        let idx = out[0] as u32;
        if let Some(pick) = pick.as_ref() {
            debug_assert!(
                (idx as usize) < pick.row_to_id().len().max(pick.rows()),
                "Qwen4 MTP 图步: 换域后的 id {idx} 落在子集域内（换域没生效？）"
            );
        }
        Ok((vec![idx], res))
    }

    /// 图 `t` 的 `res_hc` 输出块（接力链的 h 种子；图槽持久，不 free）。
    pub(super) fn qwen4_mtp_res_block(&mut self, t: usize) -> Result<Bytes> {
        let g = self
            .device
            .spec_dev_mut()
            .graphs
            .qwen4_mtp_step_mut(t)
            .ok_or_else(|| ModelError::EngineInvariant {
                what: format!("Qwen4 MTP: t={t} 图缺席（取 res_hc）"),
            })?;
        g.output_block("res_hc")
            .ok_or_else(|| ModelError::EngineInvariant {
                what: "Qwen4 MTP: res_hc 槽缺席".into(),
            })
    }

    /// **一步的接力**（设备侧，零 host 等待）：把上一步的 `tok` 输出
    /// ①拷进下一步的 `tok_ext` 槽（4 B D2D）②落进本轮接力缓冲的第 `step` 格。
    ///
    /// 判据（2026-12-15 深度轴 A/B 暴露的账）：`spec.qwen4mtp.read` p50 **0.637 ms/步**
    /// 是**等本步排水**，而链步之间它完全串行 —— d2 一轮两次 ⇒ propose 2.03 ms 里
    /// 1.28 是 GPU、0.75 是这份串行等待。改成接力后只有**轮末一次** D2H。
    pub(super) async fn qwen4_mtp_chain_hop(
        &mut self,
        from_t: usize,
        to_t: usize,
        step: usize,
    ) -> Result<()> {
        // **面归属**（M5-b 遗漏，2026-12-16 修）：MTP 的图/接力缓冲全在**末段**
        // （`spec_dev()`）；写 `dev` 会让 PP 档恒走「图缺席」分支（接力档失效）。
        let graphs = &mut self.device.spec_dev_mut().graphs;
        let src = graphs
            .qwen4_mtp_step_mut(from_t)
            .ok_or_else(|| ModelError::EngineInvariant {
                what: format!("Qwen4 MTP 接力: 源图 t={from_t} 缺席"),
            })?
            .output_block("tok")
            .ok_or_else(|| ModelError::EngineInvariant {
                what: "Qwen4 MTP 接力: 源图 tok 槽缺席".into(),
            })?;
        let dst_slot = graphs
            .qwen4_mtp_step_mut(to_t)
            .ok_or_else(|| ModelError::EngineInvariant {
                what: format!("Qwen4 MTP 接力: 目标图 t={to_t} 缺席"),
            })?
            .input_block("tok_ext")
            .ok_or_else(|| ModelError::EngineInvariant {
                what: "Qwen4 MTP 接力: 目标图 tok_ext 槽缺席".into(),
            })?;
        let dout = graphs
            .qwen4_draft_out()
            .cloned()
            .ok_or_else(|| ModelError::EngineInvariant {
                what: "Qwen4 MTP 接力: 接力缓冲缺席".into(),
            })?;
        let face = graphs
            .qwen4_mtp_step_mut(to_t)
            .ok_or_else(|| ModelError::EngineInvariant {
                what: format!("Qwen4 MTP 接力: 目标图 t={to_t} 缺席（face）"),
            })?
            .face_mut();
        let ts = std::time::Instant::now();
        face.copy_block_at(&src, 0, &dst_slot, 0, 4).await?;
        face.copy_block_at(&src, 0, &dout, step * 4, 4).await?;
        crate::exec::mrec("spec.qwen4mtp.hop", ts.elapsed());
        Ok(())
    }

    /// **轮末一次读**：把接力缓冲的前 `n` 格（F32 承载的 **token id**）读回。
    pub(super) async fn qwen4_mtp_read_drafts(&mut self, n: usize) -> Result<Vec<u32>> {
        let dout = self
            .device
            .spec_dev()
            .graphs
            .qwen4_draft_out()
            .cloned()
            .ok_or_else(|| ModelError::EngineInvariant {
                what: "Qwen4 MTP: 接力缓冲缺席（读草稿）".into(),
            })?;
        let mut buf = vec![0u8; 4 * n];
        let ts = std::time::Instant::now();
        let face = self.device.spec_dev_mut().graphs.session.face_mut();
        face.dtoh_at(&dout, 0, &mut buf).await?;
        crate::exec::mrec("spec.qwen4mtp.rd", ts.elapsed());
        Ok(buf
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]) as u32)
            .collect())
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
        // 借用纪律：`pick` 与 `face` 同出 `self.device` ⇒ 先取面（`&mut`），再从面里
        // 拿只读引用（面内字段不相交：`graphs.session` 可变 + `qwen4_head_pick` 只读）。
        let dev = self.device.spec_dev_mut();
        // 场地不借（理由见 `forward.rs` 的 `qwen4_mtp_extend_chunk`：A/B 轮转的
        // 两块都可能与在飞的 H2D / 下一 chunk 的写撞字节）⇒ 只借持久池。
        let slab = None;
        let pool = dev.interp_pool.as_mut();
        let face = dev.graphs.session.face_mut();
        let pick = dev.graphs.qwen4_head_pick.as_ref();
        let (tok, res) = draft_steps(face, st, io, pick, h, ids, base, true, slab, pool).await?;
        // `want_token = true` ⇒ 必带 res_hc 块（命名的结构事实，不是 unwrap 兜底）
        let res = res.ok_or_else(|| ModelError::EngineInvariant {
            what: "Qwen4 MTP 步（want_token=true）缺 res_hc 块".into(),
        })?;
        Ok((tok, res))
    }
}
