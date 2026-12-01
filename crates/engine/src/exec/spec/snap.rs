//! 块表写 + GDN 快照拍摄/就位。
//!
//! 方法挂在 `Engine`；私有辅助仍在父模块 `exec::spec`。

use super::*;

impl<D: DeviceClient> crate::running::Engine<D> {
    pub(in crate::exec) async fn write_bt(&mut self, sid: u64) -> Result<()> {
        // **视图态:不写全量 bt**(2026-10-23)。部分驻留档的链上有宿主占位符;
        // decode 走 `sel_pt`、verify 走逐行 `bt8`,全量 `bt` 不是权威。
        // 之前 spec 轮 `grew`/DFlash2 propose 仍无条件写 ⇒ 撞占位符守卫。
        if self.telemetry.sel.has_view() && self.device.dev.graphs.session.has_input("sel_pt") {
            return Ok(());
        }
        let table = self.memory.session(sid)?.block_table.clone();
        // ★ **双 rank 镜像**(P2.1-c,2026-10-19):页表是**每 rank 各自**的设备块 ⇒
        // TP 档必须两边都写(否则 peer 的寻址停代)。单卡档 = 原路(零分支)。
        match self.device.peer.as_mut() {
            None => {
                let face = self.device.dev.graphs.session.face_mut();
                self.device.dev.pool.write_bt(face, &table).await
            }
            Some(p) => {
                let (r0, r1) = crate::exec::join2(
                    self.device
                        .dev
                        .pool
                        .write_bt(self.device.dev.graphs.session.face_mut(), &table),
                    p.pool.write_bt(p.graphs.session.face_mut(), &table),
                )
                .await;
                r1?;
                r0
            }
        }
    }

    /// GDN 快照拍摄(E2c;块边界跨越时调用):会话格状态 → 槽位缓冲。
    ///
    /// **key = 边界块的内容身份**(逐块父链哈希;`owl_store::ChainCursor`)
    /// —— **不是**物理块号:物理块号是会被回收复用的槽号(`decref` 归零 →
    /// 自由队列 → 下次分配即拿回),拿它当键 ⇒ 槽复用后 `has_snap(旧槽号)`
    /// 命中**别人的状态** = 静默错值(定谳见 store 设计卷 §9.1)。
    /// 边界 token 段来源 = 本 turn 的完整 token 链(`prompt_ids ++ out`;
    /// prefill 期落在 prompt 内,decode 期跨到生成段)—— `fed` 单调不减。
    /// 槽位选择/LRU 覆盖写在 StatePool::capture_snap(state.rs)。
    /// **块边界事件**(唯一入口;一次算身份、三件事共用)。
    ///
    /// 三件(2026-10-19 解耦;原先全被 `snap_device_slots == 0` 一起门掉 —— **语义错**):
    /// ① **链推进 + 逐块身份哈希**(总是;身份是索引与缓存树的共同键);
    /// ② **增量登记进缓存树**(`select_partial`;不登记 ⇒ 块永远 refs==1 ⇒
    ///    结构性不可沉,超卖档直接失效);
    /// ③ **索引采集**(`index_probe`;打分的前置件);
    /// ④ **GDN 快照拍摄**(仅 `pool.snap_capacity() > 0`;前缀复用面)。
    ///
    /// 为什么必须解耦:①③ 是**超卖机制的必需品**,② 是下沉的必需品 ——
    /// 它们与"要不要拍快照"无关。旧实现把四件塞在一个 `snap_device_slots == 0 ⇒ return`
    /// 之后:关快照面 ⇒ **索引不采 + 块不入树 ⇒ 静默不沉**(实测 `snap_device_slots = 0`
    /// 档:下沉 0 块 / 不可沉 1680 块;prefill 假快 942 tok/s)。
    pub(in crate::exec) async fn capture_gdn_snap(
        &mut self,
        sid: u64,
        fed: usize,
        snap_keep: bool,
        index_now: bool,
    ) -> Result<()> {
        // **前缀段**(prefill chunk 边界)专用:prompt 页边界有跨会话共享价值
        // ⇒ Durable(可下沉宿主)。生成段边界另走
        // [`Self::capture_gdn_snap_tail`] 的 Transient 档。
        //
        // `snap_keep` = 本边界**是否值得留快照**(2026-10-20 节奏化):
        // 链推进 / 增量登记 / 索引采集**每边界必做**(它们不是为了复用),
        // 只有"拍快照 + 槽满 DtoH 下沉(159 MB ≈ 31 ms)"这一半按节奏做 ——
        // 冷长 prefill 每 512/1024 tok 都拍 = 纯开销;复用只需要**末边界** +
        // 稀疏锚点(见 `phases.rs` 的 `SNAP_EVERY`)。
        // 淘汰优先级档(2026-11-12):末边界 = Dense;消息边界按 dense/binary/extra;
        // 其余 chunk 锚点 = Extra。
        let role = self.ingress.prefill_snap_role(fed);
        self.capture_gdn_snap_tail(
            sid,
            fed,
            &[],
            owl_store::SnapDurability::Durable,
            snap_keep,
            index_now,
            role,
        )
        .await
    }

    /// 同上,但 `tail` = 最后几个**已提交尚未入 `act.out`** 的 token
    /// (spec 轮内边界快照:提交在 emit 之前,`out` 还差本轮那几枚;
    /// 位置 = `out` 尾的下一枚起 —— `out` 不变式:`out.len() = fed - prompt_len + 1`)、
    /// `durability` = 重要性档(生成段逐页边界 = [`Transient`](owl_store::SnapDurability::Transient):
    /// 链一往前就被取代 ⇒ 逐出即丢,不下沉宿主)。
    // 结构性豁免：参数就是 capture_gdn_snap_tail 的调用面，拆结构体会在热路径多一层装箱。
    #[allow(clippy::too_many_arguments)]
    pub(in crate::exec) async fn capture_gdn_snap_tail(
        &mut self,
        sid: u64,
        fed: usize,
        tail: &[u32],
        durability: owl_store::SnapDurability,
        snap_keep: bool,
        index_now: bool,
        role: owl_store::SnapRole,
    ) -> Result<()> {
        // 快照面开关(只门住第 ④ 步;前三步照走)。
        //
        // ⚠️ 2026-10-19 **两道门合并**(两条线各自加的,合入时叠加,都留):
        // ① **消费方门**(perf 线):快照的唯一消费者是**前缀复用**
        //    (`reuse_face` 要求边界快照在场;`restore_snap` 只在 prefix 命中时调用)。
        //    `prefix_cache = false` ⇒ 缓存区份额为 0 ⇒ 复用面结构上恒为 0
        //    ⇒ 每块 152MiB 的 GDN 快照(= 192 片 copy_batch,槽满还要 DtoH 下沉)
        //    是**纯浪费**,实测 67ms/块(8k 请求 ≈ 1.0s ≈ prefill 的 17%:
        //    `prefill.bnd` 3039ms → 0)。
        // ② **容量门**(本线):`snap_device_slots = 0` ⇒ 池结构上无槽(调用方已先行跳过)。
        let snap_on =
            snap_keep && self.device.snap_capacity() > 0 && self.boot.cfg.knobs.prefix_cache;
        let page = self.device.page();
        let full_blocks = fed / page;
        if page == 0 || full_blocks == 0 {
            return Ok(()); // 边界 0 = 无已完整块,无状态可拍
        }
        // 1) 纯读游标位置(借用即散)
        let start = self
            .memory
            .bank
            .session_opt(sid)
            .map(|s| s.chain.blocks())
            .unwrap_or(0);
        if self.boot.cfg.knobs.probes.debug {
            owl_shared::log_debug!(
                "dbg snap",
                "fed={fed} full_blocks={full_blocks} start={start} snap_on={snap_on} cap={} used={}",
                self.device.snap_capacity(),
                self.device.snap_used()
            );
        }
        if start >= full_blocks {
            return Ok(()); // 幂等:同一 fed 不重复拍(状态由同一 token 链唯一确定)
        }
        // 2) 取新增整块的 token 段(活跃 turn 的链面;轮内调用带 `tail`)
        let seg = self
            .ingress
            .tokens_upto_with(start * page, full_blocks * page, tail)?;
        // 3) 推进身份链(段长不符 = 结构性拒,不静默;逐块哈希在同一处重放
        //    —— 身份与游标同源 `owl_store::hash_block`)
        //
        // 逐块**图像指纹**必须在块外取(下面要 `get_mut` 会话账);来源 = 会话
        // spans(已在 submit 侧按像素盖章)⇒ 游标 / 重放 / 增量登记三处同源。
        let mut tags =
            crate::exec::turn_block_tags_with_tail(&self.ingress, &self.memory, sid, page, tail);
        // `tail`（spec 轮内已提交未入 out 的 token）也是链的一部分；
        // `turn_block_tags_with_tail` 已按 `next_rope_pos` 补齐位置签名。
        // 仍不足整块 = 结构账未齐，补零避免 advance 因长度拒；纯文本链
        // `block_tags` 返回空 = 无图像/位置身份，`advance` 接受空指纹。
        if !tags.is_empty() && tags.len() < full_blocks {
            tags.resize(full_blocks, 0);
        }
        let advance =
            self.memory
                .bank
                .advance_session_chain(sid, page, &seg, full_blocks, &tags)?;
        let key = advance.key;
        let per_block = advance.per_block;
        let parent0 = advance.parent0;
        // **S2(§25.2)**:槽位选择 + 冷快照下沉 —— 快照账的真源是 store 的
        // `StateStore`;设备池只做槽位索引。槽满时先**下沉最冷的一条**
        // (内容留宿主),沉不下(宿主满/关)才丢(响亮打点)。
        let mut captured = false;
        if snap_on {
            captured = self
                .capture_snap_at_boundary(sid, key, full_blocks, durability, role)
                .await?;
            if !captured {
                owl_shared::log_debug!(
                    "snap",
                    "边界快照准入跳过(链/索引照常):session={sid:#x} key={key:?}"
                );
            }
        }
        // **L1 键回填**(2026-11-12 二刀):本边界确实拍到了 ⇒ 记下 key,
        // 下一轮 submit 只重分类(不搬内容)。消息边界以外的 chunk 锚点
        // 不在 `msg_snaps` 里,`binary_search` 失败即忽略。
        if captured {
            if let Ok(act) = self.ingress.active_turn_mut() {
                if let Ok(i) = act.msg_snaps.binary_search(&fed) {
                    act.msg_snap_keys[i] = Some(key);
                }
            }
        }
        // **B 轴 B-0:同一处顺手采索引**(同一"块边界 + 链尾身份"事件 ⇒
        // 一次算身份、一次推进游标;索引与 GDN 快照共享边界身份)。
        // 逐块登记:物理页由**会话块表**定(池可被多会话共享;旧实现拿
        // 逻辑块号当物理页号 = 单会话且顺序分配才对)。
        // 会话块表快照(两个块共用:增量登记要真槽、索引采集要物理页)
        let bt_now: Vec<u32> = self
            .memory
            .bank
            .session_opt(sid)
            .map(|s| s.block_table.clone())
            .unwrap_or_default();
        // ── **轮内增量登记**(2026-11-25:目标前缀在飞发布)──
        //
        // 旧行为:目标链只在 turn_end 的 `publish_turn_chain` 登记。请求
        // prefill 完成并开始 decode 后,它的 245K 前缀仍只是 active
        // `block_table` 的私有块,共享前缀树里没有 ChainHash ⇒ 同前缀第二个
        // 请求在首请求 decode 期间 `match_prefix_tagged` 命中 0,整段重算。
        //
        // 这里在 **prefill 的每个页边界**把已写出的整块登记进树:
        // - `fed <= prompt_len` ⇒ 只发布 prompt 段;生成段仍留给 turn_end,
        //   避免把不稳定生成尾写进共享树;
        // - `prefix_cache` 是消费者门(树/快照/回收都在场才发布);
        // - `select_partial` 档继续走同一条路(宿主下沉需要在飞树条目)。
        //
        // `parent0` = 本次推进前的链尾(= 上次登记的尾,逐块父链连续)⇒
        // 每块一次哈希,全 prefill O(n)。只登记**真槽**块(占位块本来就在树里)。
        let prompt_boundary = self
            .memory
            .bank
            .session_opt(sid)
            .map(|s| s.prompt_boundary)
            .unwrap_or(0);
        let publish_inflight = self.boot.cfg.knobs.prefix_cache
            && self
                .ingress
                .turns
                .active()
                .map(|a| {
                    // image-gap 轮 `rope_gap=true`；**新尾巴** (fed >
                    // prompt_boundary) 仍要发布，否则恢复点后的 15k 只活
                    // 在会话块表，表释放后下一轮又只剩旧前缀。
                    fed <= a.prompt_ids.len() && (!a.rope_gap || fed > prompt_boundary)
                })
                .unwrap_or(false)
            && self
                .memory
                .bank
                .session_opt(sid)
                .map(|s| {
                    // image-gap 后 `local_chain=true`，但**新尾巴**
                    // (fed > prompt_boundary) 必须增量发布进共享树；
                    // 否则本轮 prefill 的 15k 后缀只活在会话块表，turn 结束
                    // 表一释放，下一轮又只剩 66k 前缀（3080 TTFT 10s）。
                    !s.local_chain || fed > s.prompt_boundary
                })
                .unwrap_or(false);
        if publish_inflight {
            let bt = bt_now.clone();
            let mut blk_slices: Vec<(&[u32], u32)> = Vec::new();
            let mut inc_tags: Vec<owl_store::BlockTag> = Vec::new();
            for (_, blk) in per_block.iter() {
                let slot = bt.get(*blk).copied().unwrap_or(u32::MAX);
                if owl_store::is_host_placeholder(slot) {
                    continue;
                }
                let lo = (*blk - start) * page;
                blk_slices.push((&seg[lo..lo + page], slot));
                // 指纹必须与 `blk_slices` **一一对齐**(跳过占位块时也要一起跳)
                inc_tags.push(tags.get(*blk).copied().unwrap_or(0));
            }
            if !blk_slices.is_empty() {
                let up =
                    self.memory
                        .bank
                        .register_chain_inc_tagged(parent0, &blk_slices, &inc_tags)?;
                self.memory.bank.set_chain_owner(sid, &up.inserted);
                mcnt("store.chain.inc.blocks", up.inserted.len() as u64);
                mcnt("store.chain.inc.evicted", up.evicted.len() as u64);
            }
        }
        // **B 轴 B-0:索引采集**(同一"块边界"事件;物理页由会话块表定)
        if self.boot.cfg.knobs.index_probe {
            let mut todo: Vec<(owl_store::ChainHash, usize, usize)> =
                Vec::with_capacity(per_block.len());
            for (hash, blk) in &per_block {
                let Some(phys) = bt_now.get(*blk).copied() else {
                    return Err(ModelError::Msg(format!(
                        "索引采集:逻辑块 {blk} 无物理页(块表 {} 项)",
                        bt_now.len()
                    )));
                };
                // **占位块跳过**(部分驻留档:内容在宿主 ⇒ 没有设备页可回读)。
                // 索引是**内容身份**键控的 ⇒ 该块在沉走之前就已采过(幂等早退也会挡),
                // 拿占位符当页号算 dtoh 偏移 = 越界读(27B Stage2 实测踩出)。
                if owl_store::is_host_placeholder(phys) {
                    mcnt("store.index.skip.host", 1);
                    continue;
                }
                todo.push((*hash, *blk, phys as usize));
            }
            if index_now {
                // 完整召回前一次补齐：把廉价边界攒下的项一起送进一次 D2H。
                let mut all = self.telemetry.sel.take_index_pending();
                all.append(&mut todo);
                self.memory
                    .collect_index_for_blocks(
                        &mut self.device,
                        &mut self.telemetry,
                        &self.boot,
                        &all,
                    )
                    .await?;
            } else {
                // 廉价边界：只记身份/页号，不触发 D2H（块在调和时受保护）。
                self.telemetry.sel.push_index_pending(todo);
            }
        }
        Ok(())
    }
}

impl<D: DeviceClient> crate::engine::RankDev<D> {}
