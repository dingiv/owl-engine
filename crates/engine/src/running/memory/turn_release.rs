//! **turn 收尾域**：N4 清点/强制释放与设备表归还。
//!
//! 方法以 `impl Memory` 分散在子模块；状态仍由父模块的 `Memory` 独占。

use super::*;

impl Memory {
    /// **N4 池清点**(缺口 4 的节点面):把**已在 store 池里**的 `Turn(t)` 名下块
    /// 改归属 `Cache`(池 = 共享复用面,不再是某 turn 的临时面),返回 `(块数, 字节)`。
    ///
    /// 安全性:池成员**按构造**无活持有者(只在 `free` 路径入池)⇒ 换归属不改任何
    /// 持有事实;而"真没归还"的块(不在池里)**不换** —— 它们继续归 `Turn(t)`,
    /// 继续在 N4 清单里点名 ⇒ **"池内复用"与"泄漏"从此可分**。
    /// **N4 未归还清单**(turn 收尾按块清点 `Turn(t)` 名下仍开着的块)。
    ///
    /// 2026-11-15 起 store 不再有临时复用池：任何仍开着的块都是**真未归还**，
    /// 不再有 "pooled=true 非泄漏" 的豁免分支。
    pub(crate) fn n4_report_unreturned(&self, turn: u64) -> owl_store::StoreResult<()> {
        let cell = self.bank.ledger_cell();
        let loans =
            owl_store::book_lock(&cell)?.open_loans(|o| o == owl_iface::handle::Owner::Turn(turn));
        if loans.is_empty() {
            return Ok(());
        }
        let mut agg: std::collections::BTreeMap<String, (usize, usize)> =
            std::collections::BTreeMap::new();
        for (_, l) in &loans {
            let e = agg.entry(l.name.clone()).or_insert((0, 0));
            e.0 += 1;
            e.1 += l.bytes;
        }
        let total_kib: usize = agg.values().map(|(_, b)| *b).sum::<usize>() / 1024;
        let detail: Vec<String> = agg
            .iter()
            .map(|(n, (c, b))| format!("{n} ×{c} / {}B", b))
            .collect();
        let small = loans.len() <= 4 && total_kib <= 64;
        if small {
            owl_shared::log_debug!(
                "store",
                "N4 残块(兜底将清):turn {turn} {} 块 / {total_kib} KiB —— {}",
                loans.len(),
                detail.join(" ｜ ")
            );
            return Ok(());
        }
        owl_shared::log_warn!(
            "store",
            "N4 未归还清单:turn {turn} 名下仍有 {} 块 / {total_kib} KiB 开着 —— {}",
            loans.len(),
            detail.join(" ｜ ")
        );
        Ok(())
    }

    /// **turn 末释放设备表**：表出账归还（引用减一）；历史 `tokens` 保留。
    ///
    /// 不在 turn 之间保留任何 block_table。所有块回到 store 缓存面，由
    /// 引用计数 + LRU/过期策略回收；下一轮可重新按内容命中，命中不了就重建。
    /// 这样不存在“空闲会话仍持有、store 不能动”的块。
    // Phase 3：H6 执行臂。唯一调用者是 `StoreHook::Release`；
    // engine 其它位置不得直呼。
    pub(crate) fn release_turn_table(&mut self, session_id: u64) -> Result<()> {
        // 表归还 + 会话级前缀账归零由 store 同屋完成（2026-11-15 下沉）。
        self.bank.release_turn_table(session_id)
    }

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
    pub(crate) async fn n4_force_release<D: owl_iface::contract::DeviceClient>(
        &mut self,
        ingress: &crate::running::Ingress,
        device: &mut crate::running::DeviceSet<D>,
        turn: u64,
    ) -> Result<()> {
        let (n, bytes) = self
            .drain_turn_stale(ingress, device, turn, "turn_end", None, &[])
            .await?;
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
    pub(crate) async fn drain_turn_stale<D: owl_iface::contract::DeviceClient>(
        &mut self,
        ingress: &crate::running::Ingress,
        device: &mut crate::running::DeviceSet<D>,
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
        let mut keep: Vec<u64> = ingress
            .turns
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
        keep.extend(device.dev.pending_dflash.iter().map(|p| p.root.id));
        if let Some(p) = device.peer.as_mut() {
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
            let (ids, bytes) = {
                let cell = self.bank.ledger_cell();
                let mut b = owl_store::book_lock(&cell)?;
                b.drain_owner_except(owner, Some(rank), &keep)
            };
            if ids.is_empty() {
                continue;
            }
            let face = if rank == 0 {
                Some(device.dev.graphs.session.face_mut())
            } else {
                device.peer.as_mut().map(|p| p.graphs.session.face_mut())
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
    pub(crate) fn ledger_written<D: DeviceClient>(
        &mut self,
        device: &crate::running::DeviceSet<D>,
        act: &crate::turn::ActiveTurn,
    ) -> Result<()> {
        // 无块表(paged 关)= 无链身份可发布,写账只会让 `guard()` 更保守
        if !device.dev.pool.geom.paged {
            return Ok(());
        }
        let written = act.fed.min(act.prompt_ids.len());
        if written == 0 {
            return Ok(());
        }
        let generated = act.fed.saturating_sub(act.prompt_ids.len());
        let (spans, pads) = crate::img_evict::ledger_prefix(&act.img_spans, &act.img_pads, written);
        let kept: Vec<(usize, owl_store::SnapRole, Option<owl_store::SnapKey>)> = act
            .msg_snaps
            .iter()
            .copied()
            .zip(act.msg_snap_roles.iter().copied())
            .zip(act.msg_snap_keys.iter().copied())
            .filter(|((b, _), _)| *b <= written)
            .map(|((b, role), key)| (b, role, key))
            .collect();
        // 尾锚点的取舍（"必须落在可复用前缀内"）是**账本规则**，由
        // `Store::commit_written_prefix` 统一判定；这里只把本 turn 的执行结果
        // （布局点/角色/键）原样交给账本。
        self.bank.commit_written_prefix(
            act.session_id,
            owl_store::WrittenPrefixCommit {
                prompt_ids: &act.prompt_ids,
                written,
                positions: &act.positions,
                img_spans: spans,
                img_pads: pads,
                last_snap: act.last_snap,
                last_snap_at: act.last_snap_at,
                msg_snaps: kept.iter().map(|(b, _, _)| *b).collect(),
                msg_snap_roles: kept.iter().map(|(_, role, _)| *role).collect(),
                msg_snap_keys: kept.into_iter().map(|(_, _, key)| key).collect(),
            },
        )?;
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
    pub(crate) fn drop_queued_turn(
        &mut self,
        ingress: &mut crate::running::Ingress,
        t: &crate::turn::Turn,
    ) {
        if ingress.admit_wait().map(|(id, _)| id) == Some(t.id) {
            ingress.clear_admit_wait();
        }
        self.close_admission(ingress, t.id);
    }
}
