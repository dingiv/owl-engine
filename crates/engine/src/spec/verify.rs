//! verify / fold / 草稿与 view 辅助。
//!
//! 方法挂在 `Engine`；私有辅助仍在父模块 `exec::spec`。

use super::*;
use crate::spec::{Drafter, RoundSpec};

impl<D: DeviceClient> crate::engine::Engine<D> {
    /// **回卷到 state@(pos + rows)**（spec 轮内唯一折叠口；§9.1(6)a）。
    ///
    /// 语义：`spec_snap` 缓冲（轮内**保持 pristine** = state@pos）→ 池，
    /// 再把 verify 记录的前 `rows` 行重放进池（行 0 = anchor）。
    ///
    /// - **图态** = 桶 `rows-1` 一发（fold 族叶子 = 池 GDN 态，`slots` = 会话行；
    ///   与 eager 路径**同形**）⇒ 缓冲不被写 ⇒ 同一轮可多次调用
    ///   （跨页边界： state@b 拍快照 → 再 state@fed）；
    /// - **eager 档**（无图）= 记录前缀一次 multi-root eval（零整模前向）。
    ///
    /// 调用方保证 `records` 齐（= 6 × GDN 层数）且 `1 ≤ rows ≤ depth + 1`。
    ///
    /// `rows = depth + 1` = verify 满接受（anchor + 全部草稿）；verify 记录
    /// 本身有 depth+1 行，fold 图也按 m=depth 捕获，故与 rows≤depth 同形。
    ///
    /// ⚠️ **TP 面现状**（对齐 `capture_gdn_snap` 的双 rank 形态看缺口）：rollback
    /// 目前只走本 rank（`self.device.dev`）；capture 已是 dual-rank（`snap_dev` + `join2`）。
    /// 两半不对称 = TP 真开时 fold 需同样补 peer 臂（W4A8-TP 的 lane，见其卷）。
    // 结构性豁免：参数就是 spec_fold_to 的调用面，拆结构体会在热路径多一层装箱。
    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn spec_fold_to(
        &mut self,
        gdn_slot: usize,
        records: &[Bytes],
        rows: usize,
        depth: usize,
        eager: bool,
        // 批轮栅栏（见 `fold_step_dev`）：只有 M2 批路径需要，单流恒 false。
        fence_after: bool,
        // 批记录直折（None = 旧路：折本 ring 单 verify 图的记录）；
        // Some((宽 W, 行起点 lo)) —— 记录块属于「同宽」批 verify 图。
        rec_lo: Option<(usize, usize)>,
        // **是否需要 restore**：verify 图已改「读主池、写缓冲」⇒ 主池仍是
        // state@pos，原地重放即可（`false`）；eager verify / 旧图语义下
        // 主池已被就地推进 ⇒ 必须恢复（`true`）。
        need_restore: bool,
    ) -> Result<()> {
        if rows == 0 || rows > depth + 1 {
            return Err(ModelError::Msg(format!(
                "spec fold rows={rows} 越界（active depth={depth}）"
            )));
        }
        // ★ **双 rank 镜像**(P2.1-c,2026-10-19):fold 写的是**每 rank 自己的 GDN 池**
        // ⇒ 两 rank 必须同跑(否则下一轮 verify 读到本 rank 未 fold 的状态)。
        // 与 `capture_gdn_snap` 的双 rank 形态对齐(旧注释自认的缺口);单卡 = 原路。
        // **合批 finish 走双 rank 对称的 eager fold**（2026-11-25）：
        // fold 图在 rows<depth 的双流路径上实测会把状态写坏（第二路 target
        // 归零）；eager 快照+记录重放在单流已验证，且此处对两 rank 同跑。
        // 批轮：记录块是批图的 2×rows_per 行大块 ⇒ eager 重放（按本 turn 行数切视图）
        // 结构上不适用；且 eager fold 在 TP2 本就算术错误（2026-11-26 定谳）——
        // 显式忽略 `eager` 反而更安全（响亮记一行，不静默走错路）。
        if eager && rec_lo.is_some() {
            owl_shared::log_warn!(
                "spec-fold",
                "合批轮忽略 force_eager_fold（记录 = 批图 2×rows_per 行块，eager 视图不适用；TP2 下 eager fold 本就错）"
            );
        }
        if eager && rec_lo.is_none() {
            let (dev, peer) = (&mut self.device.dev, self.device.peer.as_mut());
            crate::utils::mirror2!(dev, peer,
                d => d.fold_step_eager(gdn_slot, rows, depth, need_restore),
                p => p.fold_step_eager(gdn_slot, rows, depth, need_restore))?;
            return Ok(());
        }
        if self.device.dev.graphs.has_fold(depth) {
            // **fused 判据（M5-b）**：verify 图带 `f0` ⇒ 折叠已经在图内做完（主池已被推进）
            // ⇒ 该段**不许再折**（再折 = 已接受前缀重放第二遍，状态被推两次）。
            // 单卡档的 `need_fold` 已在 `execute_spec_round` 里把 fused 剔掉（此处
            // 走到时两段均非 fused，行为与旧版逐字相同）；PP 档首段恒非 fused（接受/
            // head 在末段）⇒ 必须折，末段若 fused 则跳过。
            let fused_dev = self
                .device
                .dev
                .graphs
                .verify_slot(depth, 0)
                .is_some_and(|g| g.has_output("f0"));
            let fused_peer = self.device.peer.as_ref().is_some_and(|p| {
                p.graphs
                    .verify_slot(depth, 0)
                    .is_some_and(|g| g.has_output("f0"))
            });
            if self.device.is_pipeline() {
                if self.device.peer.is_none() {
                    return Err(ModelError::EngineInvariant {
                        what: "spec fold: PP 档缺末段（peer）".into(),
                    });
                }
                let (dev, peer) = (&mut self.device.dev, self.device.peer.as_mut());
                if !fused_dev {
                    dev.fold_step_dev(
                        gdn_slot,
                        rows,
                        depth,
                        fence_after,
                        gdn_slot,
                        rec_lo,
                        !need_restore,
                    )
                    .await?;
                }
                if let Some(p) = peer {
                    if !fused_peer {
                        p.fold_step_dev(
                            gdn_slot,
                            rows,
                            depth,
                            fence_after,
                            gdn_slot,
                            rec_lo,
                            !need_restore,
                        )
                        .await?;
                    }
                }
                return Ok(());
            }
            let (dev, peer) = (&mut self.device.dev, self.device.peer.as_mut());
            crate::utils::mirror2!(dev, peer,
                d => d.fold_step_dev(gdn_slot, rows, depth, fence_after, gdn_slot, rec_lo, !need_restore),
                p => p.fold_step_dev(gdn_slot, rows, depth, fence_after, gdn_slot, rec_lo, !need_restore))?;
            return Ok(());
        }
        if self.device.is_pipeline() {
            return Err(ModelError::EngineInvariant {
                what: "spec fold: PP 档必须两段都有 fold 图（eager 快照重放面只折主 rank）".into(),
            });
        }
        if need_restore {
            let face = self.device.dev.graphs.session.face_mut();
            self.device
                .dev
                .pool
                .restore_spec_snap(face, gdn_slot)
                .await?;
        }
        // eager fold（E5-M4）：快照态 + 记录前缀 → state@pos+rows，
        // **零整模前向**（96 副作用根一次 multi-root eval）
        let m1 = rows;
        let m = rows - 1;
        let d = self.device.dev.pool.geom.dims;
        let key_dim = d.nk * d.hk;
        let value_dim = d.nv * d.hv;
        let views: Vec<TensorOps> = records
            .iter()
            .enumerate()
            .map(|(i, b)| {
                let shape = match i % owl_shared::config::SPEC_FOLD_RECORDS_PER_LAYER {
                    // [0] = q|k|v 打包行（行跨距 = 2K+V；`conv_replay3` 按 xs/xo_* 直读）
                    0 => vec![m1, 2 * key_dim + value_dim],
                    1 | 2 => vec![m1, d.nk, d.hk],
                    3 => vec![m1, d.nv, d.hv],
                    _ => vec![m1, d.nv],
                };
                TensorOps::of_block(b.id, d.dtype, shape)
            })
            .collect();
        let slots_t = TensorOps::from_host(
            Dtype::F32,
            vec![1],
            &[gdn_slot as f32]
                .iter()
                .flat_map(|f| f.to_le_bytes())
                .collect::<Vec<u8>>(),
        );
        let gdns: Vec<owl_models::layers::qwen35::gdn::GdnBuffers> = self
            .device
            .dev
            .pool
            .gdn_caches()
            .into_iter()
            .map(|l| owl_models::layers::qwen35::gdn::GdnBuffers {
                conv_q: l.conv_q,
                conv_k: l.conv_k,
                conv_v: l.conv_v,
                rec: l.rec,
                slots: slots_t.clone(),
            })
            .collect();
        let cu_t = TensorOps::from_host(
            Dtype::F32,
            vec![2],
            &[0.0f32, m1 as f32]
                .iter()
                .flat_map(|f| f.to_le_bytes())
                .collect::<Vec<u8>>(),
        );
        let roots = self.device.dev.boot.model.fold_tree(
            &views,
            &gdns,
            &gdns,
            &slots_t,
            &cu_t,
            gdn_slot,
            m,
            self.device.dev.env().gdn.scalar,
        )?;
        let refs: Vec<&TensorOps> = roots.iter().collect();
        // env 值语义:先取(方法借 `&self`)再借 face
        let env = self.device.dev.env();
        let face = self.device.dev.graphs.session.face_mut();
        // 这些根是 **副作用根**（核就地写 GDN 池），没人读返回值；必须走
        // side-effect 口径把根也归还，否则每轮 fold 都把根挂在 Turn(t) 名下
        // （N8：marlin/选择器图/narrow 残块的主因）。
        owl_models::interpreters::eval_ops_side_effect_env(
            &refs,
            face,
            env,
            self.device.dev.boot.tp.as_ref(),
        )
        .await?;
        Ok(())
    }

    /// 活跃会话块表 → 持久 bt 块(设备;StatePool::write_bt 落地,
    /// 本壳只解析会话块链)
    /// XQA 页表实时值 = **会话真块链**(`f32::from_bits(block_id)`;
    /// XQA 核按 `const uint32_t*` 读,与 `mem/state.rs` 的 init 编码同源),
    /// 尾部补零到池 nb(与 bt8 同律:kv_lens 限界不读)。
    ///
    /// 为什么必须有它:图里若只用常量恒等链,则**只有单会话独占池**才正确 ——
    /// agent 面每请求新会话(pi 不发 session 键),块链从空闲链续,XQA 却仍读
    /// 0..nb ⇒ 读到别家 KV(§7.6 定谳:多请求"答上一题")。
    pub(crate) fn xqa_pt_of(&self, sid: u64) -> Vec<f32> {
        let empty: &[u32] = &[];
        let table = self
            .store
            .session_opt(sid)
            .map(|s| s.block_table.as_slice())
            .unwrap_or(empty);
        // 槽容量 = 池页数。overcommit 档的会话链会大于池(select_partial),
        // XQA 此时已禁用;仍按槽容量截断,避免 verify 输入装填越界。
        let nb = self.device.pool_nb().max(1);
        let mut v: Vec<f32> = table.iter().take(nb).map(|&b| f32::from_bits(b)).collect();
        v.resize(nb, 0.0);
        v
    }

    /// **verify 的逐行视图表**(KVMem 部分驻留档;v2 臂)。
    ///
    /// 判据:
    /// - 会话链 `[0, ceil((pos+rows)/page))` **无占位符** ⇒ `None`(旧 dense 路径);
    /// - 有洞 + 有视图 ⇒ 逐行 `bt8/lens/slots`;
    /// - 有洞 + 无视图 / `pos < recall_pos` / 页越界 / 视图超容量 ⇒ 结构化 Err。
    ///
    /// `len_r = selected_tokens + (p + 1 - recall_pos)` 是**视图内 token 数**;
    /// `bt8[r]` 是选中页 ++ 尾部页(到 `p/page`),零填充到 `nb`。
    /// `slots[r]` 仍是会话链物理页的扁平槽号 —— 新 token 的 K/V 写入位不变。
    pub(crate) fn verify_view_tables(
        &self,
        sid: u64,
        pos: usize,
        rows: usize,
        page: usize,
        nb: usize,
    ) -> Result<Option<VerifyViewTables>> {
        let page = page.max(1);
        let chain = self.store.session(sid)?.block_table.clone();
        let need_pages = pos.saturating_add(rows).div_ceil(page);
        if chain.len() < need_pages {
            return Err(ModelError::Msg(format!(
                "spec verify 视图:会话链 {} 页 < 本轮回需要的 {need_pages} 页(pos={pos} rows={rows} page={page})",
                chain.len()
            )));
        }
        let has_hole = chain[..need_pages].contains(&crate::sched::PENDING_LOAD_PLACEHOLDER);
        if !has_hole {
            return Ok(None);
        }
        let view = self.telemetry.sel.view().ok_or_else(|| {
            ModelError::Msg(format!(
                "spec verify:会话链前 {need_pages} 页含宿主占位符,但选择层视图缺席\
                 (pos={pos} recall=?)。部分驻留档必须每步有视图;拒发本轮。"
            ))
        })?;
        if pos < view.recall_pos {
            return Err(ModelError::Msg(format!(
                "spec verify:pos={pos} < 视图召回点 {} —— 视图不覆盖本轮,不能用它兜洞",
                view.recall_pos
            )));
        }
        // 选中页必须是设备页且不越界(写视图时已校验,这里防账漂)。
        for &pg in &view.pages {
            if pg == crate::sched::PENDING_LOAD_PLACEHOLDER || pg as usize >= nb {
                return Err(ModelError::Msg(format!(
                    "spec verify 视图:选中页 {pg} 非法(占位符或 ≥ 池页数 {nb})"
                )));
            }
        }
        // **所有行共用同一张页表**(= 最后一行,尾部最长),只让 `kv_lens` 逐行
        // 变短。dense verify 本来就是 8 行同表 + 逐行 lens;逐行不同页表虽然
        // v2 签名支持,但会把“尾部页边界”变成 8 份输入,且实测在草稿塔族的
        // 接受行上暴露错值。同表 + 逐行 lens 与 dense 路径同构。
        let last = pos.saturating_add(rows.saturating_sub(1));
        let (pages, _) = crate::kvmem::view_pages_at(
            &view.pages,
            view.tokens,
            &chain,
            view.recall_pos,
            last,
            page,
        )
        .ok_or_else(|| {
            ModelError::Msg(format!(
                "spec verify 视图:pos={last} 在召回点 {} 之前,视图不覆盖",
                view.recall_pos
            ))
        })?;
        let mut pages = pages;
        // **verify 带宽上限**:只裁 verify 读的页链尾部;decode 仍用完整工作集。
        let verify_cap = self.boot.cfg.knobs.verify_view_tokens;
        // 返回值 = 裁后的页数（不可失败；直接用它算容量，不另算一遍）
        let pages_len = crate::kvmem::cap_view_pages(&mut pages, page, verify_cap);
        let view_cap_tokens = pages_len.saturating_mul(page);
        if pages.len() > nb {
            return Err(ModelError::Msg(format!(
                "spec verify 视图超容量:{} 页 > 池 {nb}(pos={last};选中 {}),\
                 需先重选/回灌",
                pages.len(),
                view.pages.len()
            )));
        }
        for (i, &pg) in pages.iter().enumerate() {
            if pg == crate::sched::PENDING_LOAD_PLACEHOLDER || pg as usize >= nb {
                return Err(ModelError::Msg(format!(
                    "spec verify 视图:第 {i} 页={pg} 非法(占位符或 ≥ 池页数 {nb};pos={last})"
                )));
            }
        }
        let mut bt8 = vec![0.0f32; rows.saturating_mul(nb)];
        let mut lens = vec![0.0f32; rows];
        let mut slots = vec![0.0f32; rows];
        for r in 0..rows {
            let p = pos + r;
            let raw_len = view.tokens + (p + 1).saturating_sub(view.recall_pos);
            let len = raw_len.min(view_cap_tokens);
            if verify_cap == 0 && raw_len > view_cap_tokens {
                return Err(ModelError::Msg(format!(
                    "spec verify 视图:len={raw_len} > 页容量 {view_cap_tokens}(pos={p}),视图账不平"
                )));
            }
            let row = &mut bt8[r * nb..(r + 1) * nb];
            for (i, &pg) in pages.iter().enumerate() {
                row[i] = pg as f32;
            }
            lens[r] = len as f32;
            let pg = *chain.get(p / page).ok_or_else(|| {
                ModelError::Msg(format!(
                    "spec verify 视图:写入页 {} 越界(链 {} 页,pos={p})",
                    p / page,
                    chain.len()
                ))
            })?;
            if pg == crate::sched::PENDING_LOAD_PLACEHOLDER || pg as usize >= nb {
                return Err(ModelError::Msg(format!(
                    "spec verify 视图:写入页 {}={pg} 非法(pos={p})",
                    p / page
                )));
            }
            slots[r] = (pg * page as u32 + (p % page) as u32) as f32;
        }
        if self.boot.probes.dflash_probe {
            owl_shared::log_info!(
                "view-diag",
                "verify pos={} rows={} recall={} selected={} view_tokens={} cap={} pages={} len0={} slot0={} first={:?} last={:?}",
                pos,
                rows,
                view.recall_pos,
                view.pages.len(),
                view.tokens,
                verify_cap,
                pages.len(),
                lens.first().copied().unwrap_or(-1.0),
                slots.first().copied().unwrap_or(-1.0),
                &pages[..pages.len().min(6)],
                &pages[pages.len().saturating_sub(6)..]
            );
        }
        Ok(Some(VerifyViewTables {
            bt8,
            lens,
            slots,
            pages,
        }))
    }

    /// **③ verify 轮**(S6d):`[anchor, d1..dk]` 一次前向。
    ///
    /// 图态 = 一次 replay + fold 记录(每层 6 件);eager fallback = 旧
    /// `verify_forward`。TP 档两 rank 必须同跑(verify 图含 AR,T=depth+1 行
    /// RowParallel);词表切档 = 两 rank 各出半表、rank0 host 拼接。
    ///
    /// 返回 `(ids, hidden, records, hidden_owned, row_logits, 耗时)`。
    /// `hidden_owned = true` ⇒ 调用方负责 free(eager 路的中间块)。
    #[allow(clippy::type_complexity)]
    // 结构性豁免(2026-11-02 clippy 清理):派发/契约 ABI:参数表就是调用面,拆结构体会把每个调用点变成二次装箱
    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn verify_round(
        &mut self,
        block: &[u32],
        pos: usize,
        gdn_slot: usize,
        sampler_on: bool,
        vlm_delta: i64,
        xqa_pt_v: &[f32],
        sid: u64,
        depth: usize,
        want_cand: bool,
    ) -> Result<(
        Vec<u32>,
        owl_iface::contract::Bytes,
        Vec<owl_iface::contract::Bytes>,
        bool,
        Option<Vec<f32>>,
        Option<Vec<Vec<(f32, u32)>>>,
        Option<Vec<f32>>,
        std::time::Duration,
    )> {
        let verify_elapsed;
        // **verify 图/FI plan 恒为满宽 depth+1**(2026-10-25 P0 修)。
        // 预算裁剪只作用于提交面(`execute_spec_round` 的 `live`)；
        // 这里不再收 target_rows 参数 —— 否则调用点可再次把图形状改小，
        // 复用满宽 CUDA graph 会触发 FI 尾部 CTA 自旋。
        let target_rows = block.len();
        // 图形状是 `depth+1` 行；块行数不符时**响亮拒**，不许带错形状复用图
        // （否则又回到 2026-10-25 P0 的 FI 尾 CTA 自旋）。
        if self.device.dev.graphs.verify_slot(depth, 0).is_some() && block.len() != depth + 1 {
            return Err(ModelError::EngineInvariant {
                what: format!(
                    "verify 块行数 {} != 图 depth+1 {}（预算裁剪只许改提交面）",
                    block.len(),
                    depth + 1
                ),
            });
        }
        // **视图化 verify(2026-10-23)**:先在 `vg` 借用之前取视图表 ——
        // `verify_view_tables` 只读 bank/sel;有洞 + 有视图 = 逐行表,
        // 无洞 = None(旧 dense 路径逐字不变)。
        let page = self.device.page1();
        let t_vt0 = std::time::Instant::now();
        let view_tables =
            self.verify_view_tables(sid, pos, block.len(), page, self.device.pool_nb())?;
        crate::utils::mrec("spec.prep.vt", t_vt0.elapsed());
        if view_tables.is_some() {
            // 证据面:本轮回真的走了逐行视图(而不是 dense 表)。
            owl_shared::metrics::with_metrics_store(|m| {
                m.counter_add("spec.verify.view", 1, file!(), line!());
            });
        }
        let (ids, hidden, records, hidden_owned, row_logits, cand_rows, accept) = if self
            .device
            .dev
            .graphs
            .verify_slot(depth, 0)
            .is_some()
        {
            let nb_pool = self.device.pool_nb();
            let t_pre0 = std::time::Instant::now();
            let vg = self.device.dev.graphs.verify_mut(depth)?;
            let ts = std::time::Instant::now();
            let bt_chain = {
                let s = self.store.session(sid)?;
                s.block_table.clone()
            };
            let ids_f: Vec<f32> = block.iter().map(|&v| v as f32).collect();
            let rope_base = usize::try_from(pos as i64 + vlm_delta).map_err(|_| {
                ModelError::Msg(format!(
                    "spec verify: VLM 位置为负(pos={pos}, delta={vlm_delta})"
                ))
            })?;
            let pos_f: Vec<f32> = (rope_base..rope_base + block.len())
                .map(|p| p as f32)
                .collect();
            if bt_chain.len() <= (pos + block.len() - 1) / page {
                owl_shared::log_debug!(
                    "spec-dbg",
                    "pos={pos} block={} bt_len={bt_len} page={page}",
                    block.len(),
                    bt_len = bt_chain.len()
                );
            }
            // **视图化 verify**:有洞时用逐行视图表;无洞时用旧 dense 表
            // (8 伪序列共享会话链,逐字不变)。
            let t_arr0 = std::time::Instant::now();
            let (slots_f, lens_f, bt8_f) = if let Some(v) = &view_tables {
                (v.slots.clone(), v.lens.clone(), v.bt8.clone())
            } else {
                let slots_f: Vec<f32> = (pos..pos + block.len())
                    .map(|p| (bt_chain[p / page] * page as u32 + (p % page) as u32) as f32)
                    .collect();
                let lens_f: Vec<f32> = ((pos + 1)..=(pos + block.len()))
                    .map(|p| p as f32)
                    .collect();
                // §三十一:bt8 = 页链 × depth1 平铺(8 伪序列共享页链;v2 臂用);
                // 补零到池 nb(会话链短于池时尾部补无效页 0,kv_lens 限界不读)
                let nb_total = nb_pool.max(bt_chain.len());
                let bt8_f: Vec<f32> = (0..block.len())
                    .flat_map(|_| {
                        bt_chain
                            .iter()
                            .map(|&b| b as f32)
                            .chain(std::iter::repeat_n(0f32, nb_total - bt_chain.len()))
                    })
                    .collect();
                (slots_f, lens_f, bt8_f)
            };
            // XQA 臂:semaphores 每轮清零(KV-split 归约计数;**同流序先于图回放**;
            // 参考实现 = torch sem.zero_();图内不做,故在轮侧发 memset)
            // ⚠️ 必须用 **session face**(池块的账房;verify 图 face 是另一份
            // 账本 → 传别家的块 id = 打到别的块上 → `pump: DeadBlock` 实测踩过)
            // XQA seq_lens = **整请求总 KV 长**(含块内 depth+1 个位置;u32 位型走私)
            let xqa_seq_v = [f32::from_bits((pos + target_rows) as u32)];
            // semaphores 每轮写零(图输入槽;KV-split 归约计数)。
            // `.max(1)` 与声明端同式 —— "无 XQA 面"时槽仍存在(= 1 元素),
            // 避免零长写(挂账 #7)。
            let xqa_sem_v: Vec<f32> = vec![0.0; self.device.dev.pool.xqa_sem_n().max(1)];
            // **FI 断点臂**的逐轮值(该臂未开 ⇒ 空,不写槽):
            // ① 宿主标量槽 `ctx_total`(= 本轮 kv 总长;plan 的 key)
            // ② 表四件套(q_cu/indices/indptr/last_len;u32 位型过线)
            let page_fi = page;
            let ctx_total_fi = pos + target_rows;
            // **视图档的 FI ctx 总长**(= 视图内可见 token 数;`None` = dense 旧路)。
            // 取最后一行(视图内最长那行)的可见数 —— 与 `view_pages_at` 的链一致。
            let view_tokens_fi: Option<usize> = view_tables.as_ref().map(|v| {
                let page = page.max(1);
                let _ = page;
                // 行 r 的可见数 = view.tokens + (pos+r+1 - recall_pos);取末行
                let last = pos + target_rows - 1;
                v.lens.last().map(|f| *f as usize).unwrap_or(last + 1)
            });
            // 门 = **槽在场**(槽属于**图**;判"某核在场"必须看节点/槽,不看旋钮)
            // 槽恒在 verify 图里声明(拓扑恒常);真正的“FI 臂是否消费”看单值臂。
            // **必须把槽在场与臂在场分开**:v2 档槽也在,但表不能按会话链铺
            // (overcommit 时链长 > 池页数,旧代码会写越 idx ⇒ panic)。
            let fi_slots_on =
                vg.has_input("fi_q_cu") && self.boot.cfg.knobs.env.attn.verify_arm.uses_fi();
            // **FI 臂 × 视图(2026-10-27 接通)**:FI 的页表通道是
            // `fi_indices`(一条页链)+ `ctx_total`(plan 的 key),**不是** `bt8`
            // 矩阵 ⇒ 只要把"链"和"ctx 总长"换成视图那份,v2 的逐行视图就
            // 等价成立(slots/lens 两条本来就已是视图)。此前这里直接拒,
            // 于是 select_partial 只能吃 v2 分页核:实测 verify 每轮
            // 51 ms(v2) vs 25 ms(FI) ⇒ decode 45 vs 92 t/s。
            let (fi_q_cu_v, fi_idx_v, fi_indptr_v, fi_ll_v): (
                Vec<f32>,
                Vec<f32>,
                Vec<f32>,
                Vec<f32>,
            ) = if fi_slots_on {
                // ⚠️ **必须写本轮真值**(verify 不吃桶化):T=8 的 plan split
                // chunk 数必须与核运行期 `ceil_div(kv_len, chunk)` 一致,否则
                // partial 行 stride 与 `merge_indptr` 打架(同参 A/B:桶 2048
                // ⇒ 空文本/`!!!`、42.9 t/s;真值 ⇒ 连贯 71 t/s)。
                // 视图档:链 = 视图页链(单链),ctx 总长 = 视图长度。
                let (fi_chain, ctx_total_use) = match (&view_tables, view_tokens_fi) {
                    (Some(v), Some(vt)) => (v.pages.as_slice(), vt),
                    _ => (bt_chain.as_slice(), ctx_total_fi),
                };
                let nb_used = ctx_total_use.div_ceil(page_fi).min(fi_chain.len()).max(1);
                let mut idx = vec![0f32; nb_pool];
                for (i, b) in fi_chain.iter().take(nb_used).enumerate() {
                    idx[i] = f32::from_bits(*b);
                }
                (
                    vec![0.0, f32::from_bits(target_rows as u32)],
                    idx,
                    vec![0.0, f32::from_bits(nb_used as u32)],
                    vec![f32::from_bits(
                        (ctx_total_use - (nb_used - 1) * page_fi) as u32,
                    )],
                )
            } else {
                (Vec::new(), Vec::new(), Vec::new(), Vec::new())
            };
            // **vLLM 同语义全局惩罚槽**（2026-12-18）：宿主缓存位图/计数 +
            // 本轮草稿前缀（行 r 吃 drafts[..r]）。标量每轮必写（上一 turn
            // 可能启用过）；大表仅惩罚启用时按需写。
            let (pen_scalars_v, pen_rep_bits_v, pen_out_bits_v, pen_out_counts_v) =
                if vg.has_input("pen_scalars") {
                    let active = {
                        let act = self.ingress.active_turn()?;
                        act.sampler_on && act.sampler.has_penalties()
                    };
                    if active {
                        let vocab_full = self.device.dev.boot.model.vocab_size();
                        let vals = {
                            let act = self.ingress.active_turn_mut()?;
                            act.spec.penalty.build_slots(
                                act.sampler_on,
                                &act.sampler,
                                &act.prompt_ids,
                                &act.out,
                                vocab_full,
                            )
                        };
                        (
                            vals.scalars,
                            vals.rep_bits.unwrap_or_default(),
                            vals.out_bits.unwrap_or_default(),
                            vals.out_counts.unwrap_or_default(),
                        )
                    } else {
                        (vec![1.0, 0.0, 0.0], Vec::new(), Vec::new(), Vec::new())
                    }
                } else {
                    (Vec::new(), Vec::new(), Vec::new(), Vec::new())
                };
            let pen_active = pen_scalars_v.len() == 3
                && (pen_scalars_v[0] != 1.0
                    || pen_scalars_v[1] != 0.0
                    || pen_scalars_v[2] != 0.0);
            let pen_drafts_v: Vec<f32> = if pen_active {
                let len = vg.input_len("pen_drafts").unwrap_or(0);
                let mut v = vec![0.0f32; len];
                for (i, &t) in block.iter().skip(1).take(len).enumerate() {
                    v[i] = f32::from_bits(t);
                }
                v
            } else {
                Vec::new()
            };
            let gdn_slot_v1 = [gdn_slot as f32];
            let gdn_cu_v = [0.0f32, target_rows as f32];
            // **QSA verify 步表**（Qwen4）：S=rows 个独立 query（每行一个
            // token），与 decode 的 W=1 表同构；meta 在 host 算好，图槽
            // 每轮以 u32 位型写。无 QSA（非 Qwen4）⇒ 全空。
            let (
                qsa_t2r_v,
                qsa_lpos_v,
                qsa_vis_v,
                qsa_wseq_v,
                qsa_wgroup_v,
                qsa_wslot_v,
                qsa_wpos_v,
                qsa_base_v,
                qsa_qstart_v,
                qsa_bt_u32_v,
                qsa_bt_f32_v,
            ) = if vg.has_input("qsa_t2r") {
                let (Some(_gmax), Some(qcfg)) = (
                    self.device.dev.pool.qsa_gmax(),
                    self.device.dev.pool.qsa_page_cfg(),
                ) else {
                    return Err(ModelError::EngineInvariant {
                        what: "QSA verify 图槽在场但池未附加 QSA cache（boot 顺序错）".into(),
                    });
                };
                let stride = nb_pool;
                let nb_total = bt8_f.len() / block.len();
                if stride == 0 || nb_total < stride {
                    return Err(ModelError::EngineInvariant {
                        what: format!("QSA verify: bt8 宽 {nb_total} < 池 stride {stride}"),
                    });
                }
                // QSA carry 的 S = 并发序列数（单卡 = 1），不是 verify 行数：
                // 8 行是同一序列的 q_len=8；页表只取一条链。
                // **计时（2026-12-13 W28）**：`flat` 是整条页链拷贝，`build_metadata`
                // 按整条序列建 k_work，而本轮只消费前 block.len() 条 ⇒ O(上下文) 的 host 税。
                let t_qsa_meta = std::time::Instant::now();
                let flat = bt8_f[..stride].to_vec();
                let seq_lens: Vec<usize> = vec![pos + block.len()];
                let qstart: Vec<usize> = vec![0, block.len()];
                let meta = owl_models::layers::qwen4::qsa::paged::build_metadata(
                    qcfg, &seq_lens, &qstart, &flat, stride,
                )
                .map_err(|e| ModelError::EngineInvariant {
                    what: format!("QSA verify meta: {e}"),
                })?;
                crate::utils::mrec("spec.prep.qsa", t_qsa_meta.elapsed());
                let pad = f32::from_bits(u32::MAX);
                let mut wseq = vec![0.0f32; block.len()];
                let mut wgroup = vec![0.0f32; block.len()];
                let mut wslot = vec![pad; block.len()];
                let mut wpos = vec![0.0f32; block.len()];
                for (i, w) in meta.k_work.iter().take(block.len()).enumerate() {
                    wseq[i] = f32::from_bits(w.seq);
                    wgroup[i] = f32::from_bits(w.group);
                    wslot[i] = f32::from_bits(w.slot);
                    wpos[i] = (w.group * qcfg.compress as u32) as f32;
                }
                let bt_u32: Vec<f32> = flat.iter().map(|&b| f32::from_bits(b as u32)).collect();
                (
                    meta.token_to_req
                        .iter()
                        .map(|&v| f32::from_bits(v))
                        .collect(),
                    meta.logical_positions
                        .iter()
                        .map(|&v| f32::from_bits(v))
                        .collect(),
                    meta.visible_groups
                        .iter()
                        .map(|&v| f32::from_bits(v))
                        .collect(),
                    wseq,
                    wgroup,
                    wslot,
                    wpos,
                    meta.seq_base.iter().map(|&v| f32::from_bits(v)).collect(),
                    qstart.iter().map(|&v| f32::from_bits(v as u32)).collect(),
                    bt_u32,
                    flat,
                )
            } else {
                (
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                )
            };
            // **PLE verify**：目标 Qwen4 的层 1 注入；emb 查表写图槽，
            // 槽位号走常规 f32 装填（与 decode 同律）。上下文 = pos 之前
            // `context_len` 个 token（跨 chunk 用 EOS 填充）。
            let mut ple_slots_v: Vec<f32> = Vec::new();
            let t_ple0 = std::time::Instant::now();
            if vg.has_input("ple_emb") {
                let blk = vg
                    .input_block("ple_emb")
                    .ok_or_else(|| ModelError::EngineInvariant {
                        what: "PLE verify: 图声明了 ple_emb 槽却取不到块".into(),
                    })?;
                let rt =
                    self.device
                        .dev
                        .ple
                        .as_ref()
                        .ok_or_else(|| ModelError::EngineInvariant {
                            what: "PLE verify: 图槽在场但引擎没有 PLE 运行时".into(),
                        })?;
                let (context, need) = {
                    let act = self.ingress.active_turn()?;
                    let plen = act.prompt_ids.len();
                    let hist = |i: usize| -> Option<u32> {
                        if i < plen {
                            act.prompt_ids.get(i).copied()
                        } else {
                            act.out.get(i - plen).copied()
                        }
                    };
                    let need = rt.context_len();
                    let eos = rt.cfg().eos_token_id;
                    let mut ctx_ids = Vec::with_capacity(need);
                    for back in (1..=need).rev() {
                        ctx_ids.push(if pos >= back {
                            hist(pos - back).ok_or_else(|| ModelError::EngineInvariant {
                                what: format!("PLE verify: 历史缺 token（pos={pos} back={back}）"),
                            })?
                        } else {
                            eos
                        });
                    }
                    (ctx_ids, need)
                };
                let _ = need;
                rt.emb_into(vg.face_mut(), block, &context, &blk, block.len())
                    .await?;
                ple_slots_v.push(gdn_slot as f32);
            }
            crate::utils::mrec("spec.prep.ple", t_ple0.elapsed());
            crate::utils::mrec("spec.prep.build", t_pre0.elapsed());
            crate::utils::mrec("spec.prep.arrays", t_arr0.elapsed());
            let mut ins: Vec<(&str, &[f32])> = vec![
                ("ids", ids_f.as_slice()),
                ("pos", pos_f.as_slice()),
                ("kv_slots", slots_f.as_slice()),
                ("kv_lens", lens_f.as_slice()),
                ("gdn_slot", gdn_slot_v1.as_slice()),
                ("gdn_cu", gdn_cu_v.as_slice()),
                ("bt8", bt8_f.as_slice()),
                ("xqa_seq", xqa_seq_v.as_slice()),
                ("xqa_sem", xqa_sem_v.as_slice()),
                // XQA 页表:会话真链(槽在 verify 图无条件声明;
                // 不写 = 留着恒等链 = 读到别家 KV —— §7.6)
                ("xqa_pt", xqa_pt_v),
            ];
            // 全局惩罚槽只随候选槽存在；标量每轮写，未启用时大表不写。
            if vg.has_input("pen_scalars") {
                ins.push(("pen_scalars", pen_scalars_v.as_slice()));
                if !pen_rep_bits_v.is_empty() {
                    ins.push(("pen_rep_bits", pen_rep_bits_v.as_slice()));
                }
                if !pen_out_bits_v.is_empty() {
                    ins.push(("pen_out_bits", pen_out_bits_v.as_slice()));
                }
                if !pen_out_counts_v.is_empty() {
                    ins.push(("pen_out_counts", pen_out_counts_v.as_slice()));
                }
                if !pen_drafts_v.is_empty() {
                    ins.push(("pen_drafts", pen_drafts_v.as_slice()));
                }
            }
            if !fi_q_cu_v.is_empty() {
                ins.push(("fi_q_cu", fi_q_cu_v.as_slice()));
                ins.push(("fi_indices", fi_idx_v.as_slice()));
                ins.push(("fi_indptr", fi_indptr_v.as_slice()));
                ins.push(("fi_last_len", fi_ll_v.as_slice()));
            }
            if !ple_slots_v.is_empty() {
                ins.push(("ple_slots", ple_slots_v.as_slice()));
            }
            // 设备端 greedy accept 的输入槽（图内消费；本步只提供草稿与预算上界）。
            // 真正的 live 由 execute_spec_round 预算裁剪；此处取满宽，accept 的
            // `m` 仍受 target rows 夹取，且输出消费面后续再切。
            let spec_live_v = [(block.len().saturating_sub(1)) as f32];
            let spec_drafts_v: Vec<f32> = block.iter().skip(1).map(|&v| v as f32).collect();
            if vg.has_input("spec_live") {
                ins.push(("spec_live", spec_live_v.as_slice()));
                ins.push(("spec_drafts", spec_drafts_v.as_slice()));
            }
            if !qsa_t2r_v.is_empty() {
                ins.push(("qsa_t2r", qsa_t2r_v.as_slice()));
                ins.push(("qsa_lpos", qsa_lpos_v.as_slice()));
                ins.push(("qsa_vis", qsa_vis_v.as_slice()));
                ins.push(("qsa_wseq", qsa_wseq_v.as_slice()));
                ins.push(("qsa_wgroup", qsa_wgroup_v.as_slice()));
                ins.push(("qsa_wslot", qsa_wslot_v.as_slice()));
                ins.push(("qsa_wpos", qsa_wpos_v.as_slice()));
                ins.push(("qsa_base", qsa_base_v.as_slice()));
                ins.push(("qsa_qstart", qsa_qstart_v.as_slice()));
                ins.push(("qsa_bt_u32", qsa_bt_u32_v.as_slice()));
                ins.push(("qsa_bt_f32", qsa_bt_f32_v.as_slice()));
            }
            // **FI plan 表同步(W4)**:单图档(`fi_plan_bake`)的 verify 图里 FI 核
            // 不带自携表 ⇒ 每轮必须由图外刷**当轮精确表**(t=depth+1,ctx=本轮总长)。
            // 与 decode 同律:表必须与运行期 chunk 数一一对应(T=8 过供给会错)。
            // 门 = **档位在场** + 槽在场（W5：verify 恒随 `fi_plan_bake`；槽只证
            // "本图带 FI 面"，档位证"表刷新面有人消费"）。
            // ★ **双 rank 镜像**(P2.1-c,2026-10-19):verify 图含 AR(T=depth+1 行的
            // RowParallel)⇒ 两 rank 必须同跑(否则 AR 失步;`dumb` 档实测同样挂 ⇒
            // 与草稿无关,卡点就在这一句)。单卡档 = 原路(零分支)。
            // FI 表两 rank 各自的图都要刷 ⇒ 规格传进 `verify_dev`。
            let fi_spec = if self.boot.cfg.knobs.fi_plan_bake.is_some() && fi_slots_on {
                // plan/run **同源窗口**:有滑窗层 ⇒ 滑窗 class 的表
                // (`effective_kv_len` 随窗口收缩);模型侧 verify 节点用同一编码。
                let wl =
                    if self.device.dev.pool.kv_has_swa() && self.device.dev.pool.swa_window() > 0 {
                        self.device.dev.pool.swa_window() as i32 - 1
                    } else {
                        -1
                    };
                Some(self.device.dev.pool.fi_plan_spec(
                    target_rows,
                    view_tokens_fi.unwrap_or(ctx_total_fi),
                    wl,
                ))
            } else {
                None
            };
            let t_step_v = std::time::Instant::now();
            owl_shared::log_debug!(
                "spec-round",
                "verify 镜像:ins={} peer={} fi={}",
                ins.len(),
                self.device.peer.as_mut().is_some(),
                fi_spec.is_some()
            );
            // P1.1 词表切:切档 ⇒ 两 rank 各出**半表行**、rank0 host 拼接成全表
            // （实效判据：本 rank logits 宽 < 全量；tied 档装载期已响亮拒）
            // **投机面（M5-b）**：head 在**末段**（PP 首段没有 head/logits 面）⇒
            // 词表口径一律取 `spec_dev()`（单卡 = dev，逐字不变）。
            let (head_split, half_vocab) = {
                let b = &self.device.spec_dev().boot;
                (
                    b.model.logits_vocab() != b.model.vocab_size(),
                    b.model.logits_vocab(),
                )
            };
            // **分布式 argmax 档**(2026-10-26):词表切 + 贪心 ⇒ 两 rank 各出
            // (max 值, 索引),host 只比较 2 个数/行;不再回读 4MB 半表 logits。
            // 采样档保留 logits 路径(host 采样需要完整分布)。
            let dist_argmax = head_split && !sampler_on;
            // 分布式采样(候选式):graph 有 cand 槽时不再读 logits。
            let dist_sample = want_cand;
            let want_lg = sampler_on && !dist_sample;
            let (tok_f, row_logits, cand_rows, accept) = if self.device.is_pipeline() {
                // **PP（M5-b 步③）**：首段步进（只出 `h{i}`+`r{i}`）→ 逐流 `send→recv`
                // → 末段步进 + 回读。与 decode 的 PP 臂同律（`sched/decode/mod.rs`）：
                // `StageLink` 中转缓冲**只有一份** ⇒ **必须逐流 send→recv**（M2 定谳）。
                // **时间轴（M5-d）**：所有 `spec.tl.vf.*` 都是"距本段起点"的偏移（ms），
                // p50 拼起来 = 卡1 忙 → 搬运 → 卡2 忙 的真实时间轴。
                let t_tl = std::time::Instant::now();
                mrec_at("spec.tl.vf.s0.enq", &t_tl);
                let crate::engine::DeviceSet {
                    dev, peer, link, ..
                } = &mut self.device;
                let last = peer.as_mut().ok_or_else(|| ModelError::EngineInvariant {
                    what: "spec verify: PP 档缺末段（peer）".into(),
                })?;
                let link = link.as_mut().ok_or_else(|| ModelError::EngineInvariant {
                    what: "spec verify: PP 档缺 StageLink".into(),
                })?;
                // ① 首段：FI 表 + 图入队（零回读；首段图无 tok 出口）
                //
                // **相分探针（2026-12-16 M5-c）**：PP verify 是**串行链** —— 首段步进 →
                // 段间 h 搬运 → 末段步进+回读。三段必须分开计时，否则“verify 15.5 ms”
                // 里看不到到底是哪一半在付钱（末段自身的 fi/launch/tok 已有
                // `spec.verify.pre.*.r1` 细分，首段却完全是个黑盒）。
                let t_s0 = std::time::Instant::now();
                dev.verify_dev_first(&ins, fi_spec, depth).await?;
                mrec("spec.vf.s0", t_s0.elapsed());
                mrec_at("spec.tl.vf.s0.done", &t_tl);
                // ② 段间：`h{i}` = `[rows, hidden]` f16（rows = 本轪块行数 = depth+1）
                //
                // send = 同步 D2H（**会等首段图跑完**），recv = H2D；两者分开计 ——
                // send 贵 = 首段设备时间落在这一刀；recv 贵 = 真是 PCIe/驱动往返。
                let t_ho = std::time::Instant::now();
                let mut t_ho_d = std::time::Duration::ZERO;
                let mut t_ho_h = std::time::Duration::ZERO;
                let rows = block.len();
                {
                    // **两条命令搬完 4 条流**（A2，2026-12-16）。旧实现逐流 `send→recv`
                    // ⇒ 每流一次完整往返；nsys 实测 copy 本身 1.2 µs、间隙 300–450 µs，
                    // 4 条共 ~0.94 ms/轮。`dtoh_batch` 回执按 pieces 序拼接 ⇒ 批量安全。
                    let mut srcs = Vec::with_capacity(link.streams());
                    for i in 0..link.streams() {
                        let name = format!("h{i}");
                        srcs.push(
                            dev.graphs
                                .verify_slot(depth, 0)
                                .and_then(|g| g.output_block(&name))
                                .ok_or_else(|| ModelError::EngineInvariant {
                                    what: format!("spec verify: 首段图无输出槽 {name}"),
                                })?,
                        );
                    }
                    let t_d = std::time::Instant::now();
                    link.send_all(dev.graphs.verify_mut(depth)?.face_mut(), &srcs, rows)
                        .await?;
                    t_ho_d += t_d.elapsed();
                    // 批量回读返回 = **卡1 图跑完**（dtoh_batch 先等 COMPUTE 事件）
                    mrec_at("spec.tl.vf.card0.done", &t_tl);
                    let mut dsts = Vec::with_capacity(link.streams());
                    for i in 0..link.streams() {
                        let name = format!("h{i}");
                        dsts.push(
                            last.graphs
                                .verify_slot(depth, 0)
                                .and_then(|g| g.input_block(&name))
                                .ok_or_else(|| ModelError::EngineInvariant {
                                    what: format!("spec verify: 末段图无输入槽 {name}"),
                                })?,
                        );
                    }
                    let t_h = std::time::Instant::now();
                    link.recv_all(last.graphs.verify_mut(depth)?.face_mut(), &dsts, rows)
                        .await?;
                    t_ho_h += t_h.elapsed();
                }
                mrec("spec.vf.ho", t_ho.elapsed());
                mrec_at("spec.tl.vf.ho.done", &t_tl);
                mrec("spec.vf.ho.d", t_ho_d);
                mrec("spec.vf.ho.h", t_ho_h);
                // ③ 末段：FI 表按**本段池**重算（滑窗类可能只在一段有）、
                //    槽按末段图的声明过滤（PLE/QSA 表在首段；`h{i}` 刚由 link 写叶）
                let fi_spec_last = if fi_spec.is_some() {
                    let p = &last.pool;
                    let wl = if p.kv_has_swa() && p.swa_window() > 0 {
                        p.swa_window() as i32 - 1
                    } else {
                        -1
                    };
                    Some(p.fi_plan_spec(target_rows, view_tokens_fi.unwrap_or(ctx_total_fi), wl))
                } else {
                    None
                };
                let refs_last: Vec<(&str, &[f32])> = ins
                    .iter()
                    .filter(|(n, _)| {
                        last.graphs
                            .verify_slot(depth, 0)
                            .is_some_and(|g| g.has_input(n))
                    })
                    .map(|(n, v)| (*n, *v))
                    .collect();
                let t_s1 = std::time::Instant::now();
                let (tok, _tokv, cd, lg, acc) = last
                    .verify_dev(
                        &refs_last,
                        fi_spec_last,
                        want_lg,
                        depth,
                        1,
                        false,
                        dist_sample,
                        gdn_slot,
                    )
                    .await?;
                mrec("spec.vf.s1", t_s1.elapsed());
                // `verify_dev` 内部最后是读 `tok`（阻塞到卡2 图跑完）⇒ 此刻 = **卡2 完成**
                mrec_at("spec.tl.vf.card1.done", &t_tl);
                let cands = if dist_sample {
                    Some(crate::sampling::parse_local_cands(cd.as_deref().ok_or_else(
                        || ModelError::EngineInvariant {
                            what: "PP verify:cand 槽声明了但本轮未回读".into(),
                        },
                    )?))
                } else {
                    None
                };
                (tok, lg, cands, acc)
            } else {
                let (dev, peer) = (&mut self.device.dev, self.device.peer.as_mut());
                match peer {
                    None => {
                        // **单卡采样**(2026-10-31):有 cand 槽就只回读候选(不再读
                        // `depth1 × vocab` 行 logits)。无槽(贪心 flavor)= 原路。
                        let (tok, _tokv, cd, lg, accept) = dev
                            .verify_dev(
                                &ins,
                                fi_spec,
                                want_lg,
                                depth,
                                0,
                                false,
                                dist_sample,
                                gdn_slot,
                            )
                            .await?;
                        let cands = if dist_sample {
                            Some(crate::sampling::parse_local_cands(cd.as_deref().ok_or_else(
                                || ModelError::EngineInvariant {
                                    what: "单卡 verify:cand 槽声明了但本轮未回读".into(),
                                },
                            )?))
                        } else {
                            None
                        };
                        (tok, lg, cands, accept)
                    }
                    Some(p) => {
                        // 两半都校验(纪律:`join2` 等另一半到底,吞错 = 挂住)
                        // 切档 ⇒ 两 rank 都要 logits 半表(rank0 拼接用);未切档
                        // = 原路(peer 不读 ⇒ 省那份 D2H 与 host 内存)。
                        let (r0, r1) = crate::utils::join2(
                            dev.verify_dev(
                                &ins,
                                fi_spec,
                                (sampler_on || head_split) && !dist_argmax && !dist_sample,
                                depth,
                                0,
                                dist_argmax,
                                dist_sample,
                                gdn_slot,
                            ),
                            p.verify_dev(
                                &ins,
                                fi_spec,
                                head_split && !dist_argmax && !dist_sample,
                                depth,
                                1,
                                dist_argmax,
                                dist_sample,
                                gdn_slot,
                            ),
                        )
                        .await;
                        let (_, tv1, cd1, lg1, _acc1) = r1?;
                        let (tok0, tv0, cd0, lg0, acc0) = r0?;
                        if dist_argmax {
                            let (a, b) = match (tv0, tv1) {
                                (Some(a), Some(b)) => (a, b),
                                _ => {
                                    return Err(ModelError::EngineInvariant {
                                        what: "词表切 verify:分布式 argmax 的 (值,索引) 行缺席"
                                            .into(),
                                    })
                                }
                            };
                            (dist_argmax_merge(&a, &b, half_vocab)?, None, None, None)
                        } else if dist_sample {
                            // **候选式采样**(2026-10-26):两 rank 各出 top-32,
                            // host 合并成全局候选(≤64),不再读 2MB 半表 logits。
                            let (cd0, cd1) = match (cd0, cd1) {
                                (Some(a), Some(b)) => (a, b),
                                _ => {
                                    return Err(ModelError::EngineInvariant {
                                        what: "词表切 verify:分布式采样候选行缺席".into(),
                                    })
                                }
                            };
                            (
                                tok0,
                                None,
                                Some(merge_sample_cands(&cd0, &cd1, block.len(), half_vocab)?),
                                None,
                            )
                        } else if head_split {
                            let (a, b) = match (lg0, lg1) {
                                (Some(a), Some(b)) => (a, b),
                                _ => {
                                    return Err(ModelError::EngineInvariant {
                                        what: "词表切 verify:半表行缺席(装配/读面不一致)".into(),
                                    })
                                }
                            };
                            (
                                tok0,
                                Some(crate::sampling::concat_head_rows(&a, &b, half_vocab)?),
                                None,
                                None,
                            )
                        } else {
                            (tok0, lg0, None, acc0)
                        }
                    }
                }
            };
            owl_shared::log_debug!("spec-round", "verify 完成:tok={}", tok_f.len());
            let t_read_v = std::time::Instant::now();
            let t_tok = std::time::Instant::now();
            // 后续（块句柄 / 探针）继续用主 rank 的图 —— **本 ring 的那张**
            // **投机面（M5-b）**：`hid` / `r{i}` / 词表全宽都在**末段**（PP 首段无 head、
            // 无 tail 面）⇒ 读面一律取 `spec_dev`（单卡 = dev，逐字不变）。
            // `vocab_full` 必须先取：`vg` 借住 `self.device` 直到本块结束。
            let vocab_full = self.device.spec_dev().boot.model.vocab_size();
            let n_rec = self.device.spec_dev().pool.gdn_count()
                * owl_shared::config::SPEC_FOLD_RECORDS_PER_LAYER;
            let vg = self
                .device
                .spec_dev_mut()
                .graphs
                .verify_slot_mut(depth, 0)
                .ok_or_else(|| ModelError::EngineInvariant {
                    what: format!("verify 图缺席(depth={depth}, ring={gdn_slot})"),
                })?;
            let t_lg = std::time::Instant::now();
            // E5 性能:verify 分相(step=上传+launch;read=同步+回读;
            // pure=**再排干一次** = 图独占 GPU 的尾段)。
            //
            // ⚠️ **禁止再 replay(2026-11-26 定谳)**:旧实现在这里又发一次
            // `vg.replay()` 读纯图时间 —— 但 verify 图里 GDN 的
            // `conv_fwd`/`recurrence_varlen` 是**就地对 `rec`/`conv` 读改写**
            // (非线性等:KV 写入可重放,状态更新不可重放)⇒ 多跑一遍 = 状态
            // 被推进两次 ⇒ 探针一开就**吐乱码**(实测:同一 build / 同一问题,
            // `step_profile=true` 输出乱码 12 tok 且 `al=1.0`,关掉则
            // `2+2 等于 4。` / `al=4.18`)。此前的『step_profile 不掩蔽』结论
            // 就是被这一行污染的 —— 观察力必须零副作用。
            if self.boot.probes.step_profile {
                let t_v1 = std::time::Instant::now();
                vg.face_mut().sync().await?;
                owl_shared::log_info!(
                    "verify-prof",
                    "step={:?} read={:?} tail={:?}",
                    t_read_v - t_step_v,
                    t_v1 - t_read_v,
                    t_v1.elapsed()
                );
            }
            mrec("spec.verify.step", t_read_v - t_step_v);
            // 2026-10-15:把 `verify.read` 拆开 —— 首轮归因发现它比「设备时间 + 采样」
            // 多出 ~19 ms/轮(且与采样档无关:greedy A/B 只差 0.75 ms),必须定位。
            mrec("spec.verify.tokread", t_tok.elapsed());
            mrec("spec.verify.lgread", t_lg.elapsed());
            mrec("spec.verify.read", t_read_v.elapsed());
            // P1.1:切档的设备 token 只是**半表局部** argmax ⇒ 从拼接后的全表行
            // 重算全局 argmax(贪心接受判据的唯一依据);未切档 = 原值。
            let ids: Vec<u32> = if head_split && row_logits.is_some() {
                let lg = row_logits
                    .as_ref()
                    .ok_or_else(|| ModelError::EngineInvariant {
                        what: "词表切 verify:全表行 logits 缺席(greedy 判据无据)".into(),
                    })?;
                let v = vocab_full;
                if lg.len() < block.len() * v {
                    return Err(ModelError::EngineInvariant {
                        what: format!(
                            "词表切 verify:行 logits 尺寸不符 {} < {}×{}",
                            lg.len(),
                            block.len(),
                            v
                        ),
                    });
                }
                (0..block.len())
                    .map(|r| {
                        lg[r * v..(r + 1) * v]
                            .iter()
                            .enumerate()
                            .fold((0usize, f32::NEG_INFINITY), |a, (i, &x)| {
                                if x > a.1 {
                                    (i, x)
                                } else {
                                    a
                                }
                            })
                            .0 as u32
                    })
                    .collect()
            } else {
                tok_f.iter().map(|&v| v as u32).collect()
            };
            let hidden = vg
                .output_block("hid")
                .ok_or_else(|| ModelError::EngineInvariant {
                    what: "verify 图输出槽 hid 缺席(图装配与声明不一致)".into(),
                })?;
            let records: Vec<Bytes> = (0..n_rec)
                .map(|i| {
                    vg.output_block(&format!("r{i}"))
                        .ok_or_else(|| ModelError::EngineInvariant {
                            what: format!("fold 记录槽 r{i} 缺席(图装配与声明不一致)"),
                        })
                })
                .collect::<Result<Vec<_>>>()?;
            verify_elapsed = ts.elapsed();
            (ids, hidden, records, false, row_logits, cand_rows, accept) // 图输出槽:持久,不 free
        } else {
            if view_tables.is_some() {
                return Err(ModelError::Msg(
                    "spec verify:eager 路径不支持逐行视图页表(select_partial + 有洞);\
                 请开 verify 图(不要 [graph] no_graph)"
                        .into(),
                ));
            }
            let ts = std::time::Instant::now();
            let (ids, hidden, row_logits) = self
                .verify_forward(block, pos, gdn_slot, sampler_on, vlm_delta)
                .await?;
            verify_elapsed = ts.elapsed();
            (ids, hidden, Vec::new(), true, row_logits, None, None)
        };
        Ok((
            ids,
            hidden,
            records,
            hidden_owned,
            row_logits,
            cand_rows,
            accept,
            verify_elapsed,
        ))
    }

    /// **① 轮首快照**(S6d):GDN 态回滚缓冲;仅失效时拍。
    ///
    /// ★ **双 rank 镜像**(P2.1-c,2026-10-19):快照缓冲是**每 rank 各自的池**
    /// ⇒ 两边都要拍(只拍 rank0 ⇒ peer 恢复的是陈旧/未初始化态 ⇒ 重放
    /// logits 错 ⇒ m=0 回滚路输出与裸 decode 不一致)。单卡 = 原路。
    ///
    /// 返回本次拍照耗时(已有效 = ZERO)。
    pub(crate) async fn ensure_spec_snap(
        &mut self,
        gdn_slot: usize,
    ) -> Result<std::time::Duration> {
        if self.ingress.tspec()?.spec_snap_valid {
            return Ok(std::time::Duration::ZERO);
        }
        // **共享快照缓冲的并发隔离**：本 turn 即将覆盖唯一的 spec GDN
        // 快照 ⇒ 其他活跃 turn 的“仍有效”标记必须作废（否则它们会恢复
        // 到本 turn 的 GDN 态）。单 turn 时集合为空，路径逐字节不变。
        let keep = self
            .ingress
            .executing
            .ok_or_else(|| ModelError::EngineInvariant {
                what: "spec 快照拍摄无执行 turn 选择（并发态漂移）".into(),
            })?;
        let invalidated = self.ingress.invalidate_spec_snaps_except(keep);
        if invalidated > 0 {
            owl_shared::log_debug!(
                "spec-snap",
                "共享快照重拍 ⇒ 作废其他 {invalidated} 个 turn 的 spec_snap_valid"
            );
        }
        let ts = std::time::Instant::now();
        {
            let (dev, peer) = (&mut self.device.dev, self.device.peer.as_mut());
            crate::utils::mirror2!(dev, peer,
                d => d.pool.capture_spec_snap(d.graphs.session.face_mut(), gdn_slot),
                p => p.pool.capture_spec_snap(p.graphs.session.face_mut(), gdn_slot))?;
        }
        self.ingress.tspec()?.spec_snap_valid = true;
        Ok(ts.elapsed())
    }

    /// **verify-split 在场判据**（2026-11-27）：spec 状态缓冲在场 **且** 本 depth
    /// 的 verify 图已捕获（图捕获面把缓冲烘成 GDN 出态）。两者同门 ⇒ 同一
    /// boot 内所有 spec verify 图（单 turn / 批宽）语义一致。
    pub(crate) fn spec_verify_split(&self, depth: usize) -> bool {
        // **PP（M5-b）**：verify-split 是**每段**的性质（各自的池有各自的影子），
        // 任一段是 split ⇒ 两段的主池都停在 state@pos ⇒ 必须走 fold。
        let dev_split = self.device.dev.pool.has_spec_shadow()
            && self.device.dev.graphs.verify_slot(depth, 0).is_some();
        if !self.device.is_pipeline() {
            return dev_split;
        }
        let peer_split =
            self.device.peer.as_ref().is_some_and(|p| {
                p.pool.has_spec_shadow() && p.graphs.verify_slot(depth, 0).is_some()
            });
        dev_split && peer_split
    }

    /// **② 取本轮草稿**(S6d):轮末 propose 的产物优先;首轮走 eager propose;
    /// Dumb 档 = anchor 重复。返回 (草稿, propose 耗时)。
    /// **本轮 verify 窗口（长窗口入口）**：返回 `(active depth, 后缀提案)`。
    ///
    /// 拉宽只在三条件齐备时发生：①`spec.depth_max > base`（预捕了更高档）
    /// ②`lookup` 开着 ③后缀够长（`widen_eligible`：`match_len >= widen_min`，
    /// `widen_min = 0` ⇒ 旧语义「命中盖满顶档」）。宽度只跳到顶档（中间档不捕）。
    ///
    /// 提案在这里算一遍带出去，`acquire_drafts` 复用（避免重复扫描历史）。
    pub(crate) fn plan_round_window(
        &self,
        base: usize,
    ) -> Result<(usize, Option<lookup::LookupProposal>)> {
        let rt = &self.device.dev.spec_rt;
        let max = rt.depth_max;
        if base == 0 || !rt.lookup || max <= base {
            return Ok((base, None));
        }
        let Some(p) = self.lookup_for_tail(&[])? else {
            return Ok((base, None));
        };
        let cfg = lookup::LookupCfg::from_runtime(rt);
        // 选档依据的量具：`match_len` 直方图（决定 `depth_max` 该取几）
        let ml = p.match_len;
        crate::utils::mcnt(
            match ml {
                0..=2 => "spec.lookup.ml.low",
                3 => "spec.lookup.ml.3",
                4..=5 => "spec.lookup.ml.4_5",
                6..=7 => "spec.lookup.ml.6_7",
                8..=9 => "spec.lookup.ml.8_9",
                10..=11 => "spec.lookup.ml.10_11",
                _ => "spec.lookup.ml.12p",
            },
            1,
        );
        let win = if p.is_strong(cfg) || p.widen_eligible(cfg, max) {
            lookup::widen_depth(base, max, ml, cfg.widen_min)
        } else {
            base
        };
        if win > base {
            crate::utils::mcnt("spec.widen.take", 1);
        }
        Ok((win, Some(p)))
    }

    pub(crate) async fn acquire_drafts(
        &mut self,
        token: u32,
        pos: usize,
        draft_pos: usize,
        depth: usize,
    ) -> Result<(Vec<u32>, std::time::Duration)> {
        let mut spent = std::time::Duration::ZERO;
        let drafts: Vec<u32> = if let Some(mut d) = self.ingress.tspec()?.spec_drafts_host.take() {
            // depth 联动截断(2026-10-09 depth=3 案):⑦ propose 恒产 7
            // 草稿,depth<7 时下轮 block=1+7 行装不进 T=depth+1 捕获图
            // (ids 8≠4 装填拒,pump 退役)。与轮首直调分支的
            // d.truncate(depth) 同款,收口在消费点单处。
            d.truncate(depth);
            owl_shared::log_debug!("spec-round", "acquire pos={pos} src=stored");
            d
        } else if let Some(d) = self.device.dev.spec_rt.drafter.clone() {
            // **首轮草稿**（M4：族契约；族内自己决定种子、图回放与截断）
            let ts = std::time::Instant::now();
            let spec = RoundSpec::first(token, pos, draft_pos, depth);
            let plan = d.plan(&spec)?;
            let out = Drafter::propose(&d, &mut *self, &spec, &plan).await?;
            spent = ts.elapsed();
            out.tokens
        } else {
            vec![token; depth] // Dumb:哑草稿 = anchor 重复
        };
        // **suffix/lookup 覆盖**（2026-12-13，抄 Strata `suffix_draft`
        // `engine/src/program/generate.cpp:1176`）：落后缀在历史里强命中时，
        // 用**匹配点之后的内容**整块接管草稿（与来源无关：stored / MTP / dumb 都算）。
        // 判据 = `is_strong`（match_len ≥ lookup_nstrong）或 `agree`（首猜与 MTP 一致）。
        let mut drafts = drafts;
        if self.device.dev.spec_rt.lookup && depth > 0 {
            if let Some(p) = self.lookup_for_tail(&[])? {
                let cfg = crate::spec::LookupCfg::from_runtime(&self.device.dev.spec_rt);
                let agree = p.valid > 0 && drafts.first() == p.tokens.first();
                // **拉宽轮**（C 线 §6.2 移植）：本轮 depth 高于标称档时，草稿源
                //（stored / 首轮 eager / MTP）只产标称档那么多位 ⇒ 必须由后缀铺满，
                // 否则尾部只能填重复值（能跑但对 AL 是负的）。判据 = 与
                // `plan_round_window` 同一个 `widen_eligible`（弱命中也算"本轮是被
                // 后缀拉宽的"）。`depth_max=0` 档 `widened` 恒 false ⇒ 行为不变。
                let widened = depth > self.device.dev.spec_rt.depth;
                let wide_ok = widened && p.widen_eligible(cfg, self.device.dev.spec_rt.depth_max);
                if p.is_strong(cfg) || (cfg.agree > 0 && agree) || wide_ok {
                    mcnt("spec.lookup.take", 1);
                    mcnt("spec.lookup.take_len", p.valid as u64);
                    if wide_ok && !p.is_strong(cfg) {
                        mcnt("spec.lookup.take.wide", 1);
                    }
                    drafts = p.full_drafts(depth);
                }
            }
        }
        Ok((drafts, spent))
    }

    /// verify 块前向(E5-M2b):prefill 通道 T = 块长(base = F,FI 表四件套
    /// 同款)。双树求值:树一 = last_hidden(根块存活返回 —— extend 同迭代
    /// 消费);树二 = lm_head → 逐行 argmax → 行栈(引用树一根)。返回
    /// (各行 argmax = 各位置贪心提名,hidden 块 [t, hidden];调用方在
    /// extend 后显式 free)。
    /// **eager verify(回滚/重放路)** —— 双 rank 镜像(P2.1-c):设备半在
    /// [`crate::engine::RankDev::verify_forward_dev`];单卡档 = 原路(零分支)。
    /// `pos_delta` = VLM m-RoPE 偏移(只加 rope pos;KV slots/lens 用 `base`)。
    pub(crate) async fn verify_forward(
        &mut self,
        block: &[u32],
        base: usize,
        gdn_slot: usize,
        want_logits: bool,
        pos_delta: i64,
    ) -> Result<(Vec<u32>, owl_iface::contract::Bytes, Option<Vec<f32>>)> {
        let bt_chain = {
            let act = self.ingress.active_turn()?;
            let s = self
                .store
                .session_opt(act.session_id)
                .ok_or_else(|| ModelError::EngineInvariant {
                    what: format!("verify_forward: 会话 {:#x} 不在账", act.session_id),
                })?;
            s.block_table.clone()
        };
        // P1.1 词表切:切档 ⇒ 两 rank 都读半表行(rank0 host 拼接);
        // 未切档 = 调用方原值(peer 那份 D2H 不付)。
        // 实效判据 = 本 rank logits 宽 < 全量(不读意图位;在借用之前取)。
        let head_split = self.device.head_split_active();
        let (dev, peer) = (&mut self.device.dev, self.device.peer.as_mut());
        let want_logits = want_logits || head_split;
        let half_vocab = dev.boot.model.logits_vocab();
        let out = match peer {
            None => {
                dev.verify_forward_dev(block, base, gdn_slot, want_logits, &bt_chain, pos_delta)
                    .await?
            }
            Some(p) => {
                // 两半都校验(纪律:`join2` 等另一半到底,吞错 = 挂住)
                let bt_p = bt_chain.clone();
                let peer_fut = async move {
                    let r = p
                        .verify_forward_dev(block, base, gdn_slot, want_logits, &bt_p, pos_delta)
                        .await;
                    if let Err(ref e) = r {
                        owl_shared::log_error!("spec-mirror", "peer verify_forward 失败: {e}");
                    }
                    r
                };
                let (r0, r1) = crate::utils::join2(
                    dev.verify_forward_dev(
                        block,
                        base,
                        gdn_slot,
                        want_logits,
                        &bt_chain,
                        pos_delta,
                    ),
                    peer_fut,
                )
                .await;
                let (_, _, lg1) = r1?;
                let (ids0, hid0, lg0) = r0?;
                if head_split {
                    // 半表行 → 全表行(rank0 低半 ++ rank1 高半),再按全表重算
                    // 每行 argmax —— 设备 ids 在切档下是**局部** index,不可用。
                    let (a, b) = match (lg0, lg1) {
                        (Some(a), Some(b)) => (a, b),
                        _ => {
                            return Err(owl_iface::contract::ModelError::EngineInvariant {
                                what: "词表切 verify_forward:半表行缺席(镜像/读面不一致)".into(),
                            })
                        }
                    };
                    let full = crate::sampling::concat_head_rows(&a, &b, half_vocab)?;
                    let v = dev.boot.model.vocab_size();
                    if full.len() < block.len() * v {
                        return Err(owl_iface::contract::ModelError::EngineInvariant {
                            what: format!(
                                "词表切 verify_forward:全表行尺寸不符 {} < {}×{}",
                                full.len(),
                                block.len(),
                                v
                            ),
                        });
                    }
                    let ids: Vec<u32> = (0..block.len())
                        .map(|r| {
                            full[r * v..(r + 1) * v]
                                .iter()
                                .enumerate()
                                .fold((0usize, f32::NEG_INFINITY), |a, (i, &x)| {
                                    if x > a.1 {
                                        (i, x)
                                    } else {
                                        a
                                    }
                                })
                                .0 as u32
                        })
                        .collect();
                    (ids, hid0, Some(full))
                } else {
                    (ids0, hid0, lg0)
                }
            }
        };
        Ok(out)
    }
}
