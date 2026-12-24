//! **turn 收尾域**：N4 清点/强制释放与设备表归还。
//!
//! 这些方法直接落在 `impl<D> Engine<D>`；状态字段直接挂在 Engine 上。

use super::*;

impl<D: DeviceClient> Engine<D> {
    /// **N4 兜底释放**(2026-10-20;§78 P1 的收口)。
    ///
    /// **为什么需要**:`n4_report_unreturned` 只**报告**不处置。实测 27B 4k prefill
    /// 每 turn 有 ~1000 块挂在 `Turn(t)` 名下从不归还(名单 = 整层前向中间量)
    /// ⇒ 第 2 个长 turn 就撞 `vram-hard-budget`(要 2 KiB 也发不出)。
    ///
    /// **分工**(与 N6 池排空同律):决策+结清在 store(`drain_owner`:删借出登记 +
    /// 出三层账 + 摘池索引),执行在这里(`free_settled`:只发驱动 free,不补事件)。
    ///
    /// **纪律**:
    /// - 释放前 WARN 已由 `n4_report_unreturned` 打过(**名字/字节** = 定位材料),
    ///   这里补一条 INFO 的"已收口"账(不许因为兜住了就静默);
    /// - 驱动 free 失败 = **上抛**(收尾路径会响亮留痕;账已在 store 结清,记得
    ///   显存已经回不来了 —— 这是硬错,不是可重试的软错);
    /// - 只碰 `Turn(t)` 归属 —— 图/池/会话各有归属,不会被误伤。
    pub(crate) async fn n4_force_release(&mut self, turn: u64) -> Result<()> {
        let (n, bytes) = self.drain_turn_stale(turn, "turn_end", None, &[]).await?;
        if n == 0 {
            return Ok(());
        }
        owl_shared::log_info!(
            "store",
            "N4 兜底释放:turn {turn} {n} 块 / {} KiB 结清并归还驱动(逐 rank 归各自面)",
            bytes / 1024
        );
        Ok(())
    }

    /// **提前释放(段边界)**:把 `Turn(t)` 名下**仍开着**的块逐 rank 结清。
    ///
    /// 为什么要有"提前"这一档(2026-10-20 用户裁决):turn 收尾才收口 = 长 prefill
    /// 的残块在**整个 turn 内**累积(27B TP 实测 peer 每 chunk ≈94 MB,128k 就把
    /// 12 GB 余量吃光)。客户端 `DeviceHandle` 是**唯一咽喉** —— 每次分配都进了
    /// store 账(带 rank/owner),所以"该 chunk 的中间量已经死了"这件事客户端全知:
    /// 在**下一个 chunk 起点**把上一 chunk 遗留的 `Turn(t)` 块结清即可。
    ///
    /// 判据(不动长命面):只碰 `Owner::Turn(t)` —— 权重/池/图/会话各有归属,
    /// 且调用点保证此刻上一 chunk 的前向已全部入队(同流 free 保序)。
    ///
    /// `only` = 只结清某一个 rank（PP 乒乓档用：两张卡的"安全时刻"不同 ——
    /// 首段的 D2H 才排空 COMPUTE，末段的 H2D 才整流对端）；
    /// `keep_extra` = 调用方要在飞保住的块（乒乓档的管道载荷）。
    ///
    /// 返回 `(块数, 字节)`。
    pub(crate) async fn drain_turn_stale(
        &mut self,
        turn: u64,
        tag: &'static str,
        only: Option<u8>,
        keep_extra: &[u64],
    ) -> Result<(usize, usize)> {
        let owner = owl_iface::handle::Owner::Turn(turn);
        // **例外集:本 turn 内跨相位存活的块**。
        //
        // 今天只有一件:VLM 塔输出 `merged`(首 chunk 评出,逐 chunk 当 scatter
        // 的输入复用)。它同样是 `Owner::Turn(t)`,但**不是**"上一 chunk 的残块"——
        // 清掉它 = 下一 chunk 的 `image_scatter` 拿到 `DeadBlock`
        // (2026-10-21 VLM 单图基线实测:**首个 chunk 后**塔输出即被此处 free)。
        // 将来若再出现"跨 chunk 长命"的 turn 块,一律加到这里(单点登记)。
        let mut keep: Vec<u64> = self
            .ingress
            .active()
            .ok()
            .map(|a| {
                [a.vlm.as_ref(), a.vlm_peer.as_ref()]
                    .into_iter()
                    .flatten()
                    .filter_map(|v| v.merged.as_ref().map(|(b, _, _)| b.id))
                    .collect()
            })
            .unwrap_or_default();
        // **DFlash2 延迟 encode 的 tap 根块**同样跨 chunk 存活（2026-11-13）：
        // 它们 Owner::Turn(t)，但 encode 挪到首 token 之后 ⇒ 不能在本边界被
        // 当“上一 chunk 残块”清掉。双 rank 的 id 都进 keep（按 rank 过滤在
        // drain_owner_except 内做）。
        keep.extend(self.device.dev.pending_dflash.iter().map(|p| p.root.id));
        if let Some(p) = self.device.peer.as_mut() {
            keep.extend(p.pending_dflash.iter().map(|p| p.root.id));
        }
        // **调用方声明的在飞块**（PP 乒乓：管道里的首段出口块下一拍才 D2H）。
        keep.extend_from_slice(keep_extra);
        // **逐 rank 分账**:两 rank 共用一本账,但块在**各自的 server** 块表里 ——
        // 把 rank1 的 id 交给 rank0 的 server = 找不到 ⇒ 静默漏(实测 434/1010)。
        let mut total = (0usize, 0usize);
        let ranks = match only {
            Some(r) => r..r.saturating_add(1),
            None => 0..2u8,
        };
        for rank in ranks {
            let cell = self.store.ledger_cell();
            let (ids, bytes) = cell.drain_owner_except(owner, Some(rank), &keep)?;
            if ids.is_empty() {
                continue;
            }
            let face = if rank == 0 {
                Some(self.device.dev.graphs.session.face_mut())
            } else {
                self.device
                    .peer
                    .as_mut()
                    .map(|p| p.graphs.session.face_mut())
            };
            let Some(face) = face else {
                // 单卡档不该有 rank1 的账;有 = 账目串了 ⇒ 响亮(不静默丢)
                owl_shared::log_error!(
                    "store",
                    "N4 兜底释放:rank{rank} 有 {} 块待还,但本引擎**无 rank1 束** —— 账目串了",
                    ids.len()
                );
                return Err(ModelError::Msg(format!(
                    "N4 兜底释放:rank{rank} 无对应设备面(ids={})",
                    ids.len()
                )));
            };
            let n = ids.len();
            face.free_settled(&ids).await?;
            total.0 += n;
            total.1 += bytes;
        }
        if total.0 == 0 {
            return Ok((0, 0));
        }
        owl_shared::metrics::with_metrics_store(|m| {
            m.counter_add(
                &format!("store.{tag}.stale_blocks"),
                total.0 as u64,
                file!(),
                line!(),
            );
            m.counter_add(
                &format!("store.{tag}.stale_bytes"),
                total.1 as u64,
                file!(),
                line!(),
            );
        });
        Ok(total)
    }

    /// **中断落账**(2026-11-03 前缀缓存命中修复):把**已确认的 prompt 前缀**
    /// 写回会话账。
    ///
    /// # 为什么必须落
    ///
    /// `Release(Abort)` 的链登记以**会话账**为 token 源
    /// (`register_chain_owned(&s.tokens, &s.block_table, ..)`)。客户端中断时
    /// `commit_turn` 不会跑 ⇒ 账还停在上一轮 ⇒ 本 turn 算出来的整段前缀
    /// **没有内容身份** ⇒ 下一个同前缀请求 `match_prefix` 命中 0 ⇒ 整段重算
    /// (2026-11-03 真机实测:5850 tok prompt 中断后再提交,`cache=32/5865`,
    /// prefill 5833 tok / 2.39 s —— 本应只 prefill 新增的 41 tok)。
    ///
    /// # 记账口径 = **已算完的 prompt 前缀**,不含生成段
    ///
    /// - `p = min(fed, prompt_len)`:`fed` 是 KV 推进指针(KV 有效域恒为
    ///   `[0, fed)`),prefill 每 chunk / decode 每步都推进它 ⇒ 中断在
    ///   prefill 中段也只登记真的算完的那一截;
    /// - **生成段故意不入账**:它没交付给客户端(中断即被前端丢弃),
    ///   而一旦写进账本,下一轮 `positions_after_splice` 会看到
    ///   "旧账尾巴 ≠ 新 prompt" ⇒ 位置账/复用面错位。
    /// - 位置账/图像段账**同源截短** —— 否则下一轮 `unpad`/leave-gap 会按
    ///   错坐标算(`apply_image_leave_gap` 的中途落账同律)。
    ///
    /// 链登记本身由 `Release(Abort)` 统一做(单一产地:H3 只在一处);
    /// 本函数只写账,不碰设备也不碰树。
    pub(crate) fn ledger_written(&mut self, act: &crate::sched::turn::ActiveTurn) -> Result<()> {
        // 无块表(paged 关)= 无链身份可发布,写账只会让 `guard()` 更保守
        if !self.device.dev.pool.geom.paged {
            return Ok(());
        }
        let raw_written = act.fed.min(act.prompt_ids.len());
        if raw_written == 0 {
            return Ok(());
        }
        let generated = act.fed.saturating_sub(act.prompt_ids.len());
        // 边界 clamp（不切半张图/半块 pad）、span/pad/布局过滤与尾锚点选择
        // **全部在 store 内完成**；快照布局由 store 自持 active turn_gate 读取，
        // engine 只报本 turn 的完整事实，不再自己裁/拼会话数组后再交给 store 落账。
        let written = self.store.commit_written_prefix(
            act.session_id,
            owl_store::protocol::WrittenPrefixCommit {
                prompt_ids: &act.prompt_ids,
                requested_written: raw_written,
                positions: &act.positions,
                msg_snaps: &act.msg_snaps,
                msg_snap_roles: &act.msg_snap_roles,
                msg_snap_keys: &act.msg_snap_keys,
                img_spans: act.img_spans.clone(),
                img_pads: act.img_pads.clone(),
            },
        )?;
        let max_pos = if act.positions.len() >= written {
            crate::session_state::max_pos_of(&act.positions[..written])
        } else {
            0
        };
        self.session_runtime.set_max_pos(act.session_id, max_pos);
        let kept_positions = if act.positions.len() >= written {
            act.positions[..written].to_vec()
        } else {
            Vec::new()
        };
        self.session_runtime
            .set_tokens(act.session_id, act.prompt_ids[..written].to_vec());
        self.session_runtime
            .set_positions(act.session_id, kept_positions);
        self.session_runtime
            .set_prompt_boundary(act.session_id, written);
        if written != raw_written {
            owl_shared::log_debug!(
                "prefix",
                "中断落账切点由 store 收回到合法边界:session={:#x} turn={} fed={} written={}（不缓存半张图/半块 pad）",
                act.session_id,
                act.id,
                raw_written,
                written
            );
        }
        owl_shared::log_info!(
            "prefix",
            "中断落账:session={:#x} turn={} prompt 前缀 {} tok 入账(生成段 {generated} tok 不入缓存)⇒ 交给 Release(Abort) 发布链身份",
            act.session_id,
            act.id,
            written
        );
        Ok(())
    }

    /// **排队 turn 的统一终局清理**（F-18）：排队 turn 没占设备资源
    /// （块链/GDN 行都在 `start_one` 才借），也不动会话账 —— 会话是持久资产
    /// （2026-11-16 内容身份），一条排队请求被取消/拒收不应抹掉历史。
    /// 三条终局（准入拒/准入超时/客户端取消）必须走同一处，否则又是一套语义。
    pub(crate) fn drop_queued_turn(&mut self, t: &crate::sched::turn::Turn) {
        if self.ingress.admit_wait().map(|(id, _)| id) == Some(t.id) {
            self.ingress.clear_admit_wait();
        }
        self.close_admission(t.id);
    }
}
