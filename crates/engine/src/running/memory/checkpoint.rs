//! **KV checkpoint 域**：主动复制已算好的 KV 到盘层（不改变驻留账）。
//!
//! 方法以 `impl Memory` 分散在子模块；状态仍由父模块的 `Memory` 独占。

use super::*;

impl Memory {
    /// **KV 主动 checkpoint（S6.2）**：把活跃会话已算出的 KV 块**复制**一份到盘层。
    ///
    /// 与旧路径（`spill_kv_to_disk`）的区别只有**驱动条件**：
    /// - 旧 = 宿主压力票 ⇒ 宿主够大时永不落盘 ⇒ 重启后索引在、内容不在（召回=0）；
    /// - 本 = **定期主动**（磁盘层启用后按 [`CheckpointPolicy`] 自动）。
    ///
    /// 三条纪律：
    /// 1. **复制语义**：设备块走只读 D2H（`plan_read_blocks`）后归还缓冲、不解绑；
    ///    宿主块只 clone 字节 —— 运行期驻留与账**一律不动**；
    /// 2. **只写连续前缀**：boot 的 `adopt_disk_chains` 以"内容在场"截断到连续前缀，
    ///    所以遇到"既不在设备也不在宿主"的洞（未算/已丢）立即停，**绝不跳块**；
    /// 3. **配额小步**：一次最多写 `quota_bytes`（按块向下取整），中断即停 ——
    ///    已写部分仍是合法前缀，多轮小步自然铺满整链。
    pub(crate) async fn checkpoint_session_kv<D: owl_iface::contract::DeviceClient>(
        &mut self,
        device: &mut crate::running::DeviceSet<D>,
        tokens: &[u32],
        tags: &[owl_store::BlockTag],
        quota_bytes: usize,
        protect_sessions: &[u64],
    ) -> Result<CheckpointStats> {
        let mut out = CheckpointStats::default();
        if quota_bytes == 0 || !self.bank.disk_enabled() {
            return Ok(out);
        }
        // **索引与内容成对**（幂等补写；空转拍内容写盘时索引可能还没落）。
        {
            if let Err(e) = crate::mem::disk_runtime::write_chain_index(
                &mut self.bank,
                tokens,
                tags,
                device.dev.pool.geom.page,
            )
            .await
            {
                owl_shared::log_warn!("store", "checkpoint 侧索引补写失败(内容仍写):{e}");
            }
        }
        // **身份来源 = tokens**（store 侧统一重算）：盘上内容的键必须与
        // `ChainIndex` 同源；store 同时负责跳过盘上已有前缀、按真实 carrier
        // 分出 D2H / host clone，并在盘上-only 处截断（不再由 engine 拿
        // `KvStore` 的二值 `locate` 猜层）。
        let Some(plan) = self.bank.plan_checkpoint_kv(tokens, tags, quota_bytes)? else {
            return Ok(out);
        };
        let blk = plan.block_bytes;
        let mut spill = crate::mem::disk_runtime::SpillStats::default();
        // ④ 宿主副本：clone 字节写盘（缓冲不动 = 复制语义）
        {
            crate::mem::disk_runtime::spill_host_blocks(
                &mut self.bank,
                &plan.host,
                protect_sessions,
                &mut spill,
            )
            .await?;
        }
        // ⑤ 设备块：批量只读 D2H → 交给 disk_runtime 逐槽写盘 → 归还缓冲
        if !plan.dev.is_empty() {
            let owl_store::ReadPlan {
                chains,
                pieces,
                table,
                ..
            } = {
                let mut rp = self.bank.plan_read_blocks(&plan.dev)?;
                self.bank.begin_read_blocks_plan(&mut rp)?;
                rp
            };
            if !chains.is_empty() {
                let t = device
                    .swap_all_ranks(
                        self.bank.world().max(1),
                        owl_iface::contract::SwapDir::Out,
                        &pieces,
                        table,
                    )
                    .await?;
                {
                    crate::mem::disk_runtime::spill_device_table(
                        &mut self.bank,
                        &chains,
                        &t,
                        blk,
                        protect_sessions,
                        &mut spill,
                    )
                    .await?;
                }
                self.bank.recycle_read_plan(t);
            }
        }
        out.dev_blocks = spill.dev_blocks;
        out.host_blocks = spill.host_blocks;
        let wrote = out.dev_blocks + out.host_blocks;
        out.bytes = wrote * blk;
        // ⑥ **尾部边界快照必须一起落盘**（否则召回等于 0）。
        //
        // 为什么：`reuse_face` 要求复用面的**尾边界有 GDN 快照**（混合模型的
        // 状态不能只靠 KV 块重建）；快照不在盘上 ⇒ `state.locate == None` ⇒
        // m 一路裁到 0 ⇒ `plan_fresh`（**实测：只 checkpoint KV 时，重启后
        // `cache=0/4753`，全量重算 2.4 s**）。
        //
        // 语义上快照用**搬家**（设备/宿主 → 盘），不是复制：一份 148 MiB，
        // 复制会白吃宿主；丢掉的快照是可重建的锚点（复用点变近，不是错值），
        // 下次命中由 `fill_snap_from_disk` 回填。
        // **窗口内所有 Durable 锚点都落盘**(2026-11-01 P1 收尾)。
        //
        // 旧实现只落**链尾那一张** ⇒ `reuse_face` 从命中面尾部往回找快照时,
        // 只有尾边界可用/或者干脆没有(实测 `m_raw=1398/3072`,尾快照层=None);
        // 复用面被削到 1/3。这里按"已写进盘的块前缀"逐个边界落盘,
        // 盘不够就停(配额由共享磁盘总池管,谁先到顶谁截断)。
        // 部分写失败时只能保证 `already + 实际写成功` 的前缀；完整成功才
        // 用 store 计划的全链（含之前已在盘上的前缀）。
        let planned = plan.dev.len() + plan.host.len();
        let prefix_end = if wrote == planned {
            plan.chain.len()
        } else {
            (plan.already_on_disk + wrote).min(plan.chain.len())
        };
        out.snap_disk = self
            .checkpoint_prefix_snaps(device, &plan.chain[..prefix_end], protect_sessions)
            .await?;
        Ok(out)
    }

    /// **turn 收口的 checkpoint 调度**（门 + 节拍 + 日志/指标）。
    // 结构性豁免：参数就是 maybe_checkpoint_kv 的调用面，拆结构体会在热路径多一层装箱。
    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn maybe_checkpoint_kv<D: owl_iface::contract::DeviceClient>(
        &mut self,
        device: &mut crate::running::DeviceSet<D>,
        ingress: &crate::running::Ingress,
        boot: &crate::running::BootCtx,
        hk: &mut crate::housekeeping::Housekeeping,
        sid: u64,
        tokens: &[u32],
        tags: &[owl_store::BlockTag],
    ) -> Result<()> {
        let policy = boot.cfg.knobs.checkpoint_policy;
        // 策略是内部维护：没有配置开关；磁盘层没接线或测试显式关路径才跳过。
        if policy.step_bytes == 0 || !self.bank.disk_enabled() {
            return Ok(());
        }
        if !policy.min_gap.is_zero() && !hk.kv_checkpoint_due(policy.min_gap) {
            return Ok(());
        }
        hk.mark_kv_checkpoint();
        let t0 = std::time::Instant::now();
        let protect_sessions = ingress.active_session_ids();
        let st = self
            .checkpoint_session_kv(device, tokens, tags, policy.step_bytes, &protect_sessions)
            .await?;
        if st.blocks() > 0 || st.snap_disk {
            owl_shared::log_info!(
                "store",
                "KV checkpoint:session={sid:#x} 写 {} 块 / {} MiB(设备 {} · 宿主 {})· 锚点快照 {} in {:?}",
                st.blocks(),
                st.bytes >> 20,
                st.dev_blocks,
                st.host_blocks,
                if st.snap_disk { "已落盘" } else { "无(该链尚无 Durable 锚点)" },
                t0.elapsed()
            );
            owl_shared::metrics::with_metrics_store(|m| {
                m.counter_add(
                    "store.disk.checkpoint.blocks",
                    st.blocks() as u64,
                    file!(),
                    line!(),
                );
                m.counter_add(
                    "store.disk.checkpoint.bytes",
                    st.bytes as u64,
                    file!(),
                    line!(),
                );
                if st.snap_disk {
                    m.counter_add("store.disk.checkpoint.snap", 1, file!(), line!());
                }
            });
        }
        Ok(())
    }

    /// **关停刷盘的磁盘腾位**（session 感知；2026-12-02）。
    ///
    /// 盘池是 KV + GDN 快照共享总账。旧行为在关停时只允许“逐快照”，旧 KV
    /// 一旦把盘占满，新会话的 KV 就一块也写不进去；且不区分会话，等于把
    /// 最老的历史和刚算完的前缀当成同一优先级。
    ///
    /// 这里只逐**未入选**的会话：`protect_sessions` = active + 已成功刷盘的
    /// 会话；`protect_chain` = 当前会话整链（防 session 归属缺失的块）。
    /// 先 KV 后快照，腾够 `need_bytes` 即停；不会动入选会话的配对资产。
    async fn evict_disk_for_shutdown(
        &mut self,
        protect_sessions: &[u64],
        protect_chain: &std::collections::HashSet<owl_store::ChainHash>,
        protect_snaps: &std::collections::HashSet<owl_store::SnapKey>,
        need_bytes: usize,
    ) -> Result<usize> {
        if need_bytes == 0 {
            return Ok(0);
        }
        let protect_sessions: std::collections::HashSet<u64> =
            protect_sessions.iter().copied().collect();
        let kv_block = self.bank.kv_disk_block_bytes().unwrap_or(0);
        let snap_block = self.bank.snap_disk_block_bytes().unwrap_or(0);

        // KV 先走：盘上 KV 是跨重启恢复的主内容，但**未入选**的旧会话
        // 只是历史；腾位命中集必须排除 active/已入选/当前链。
        let kv_plan = self.bank.kv_disk_plan_evict_sessions(usize::MAX, &[], &[]);
        let mut kv_keys = Vec::new();
        let mut kv_paths = Vec::new();
        let mut freed = 0usize;
        for (key, path) in kv_plan.victims {
            if freed >= need_bytes {
                break;
            }
            if protect_chain.contains(&key)
                || protect_sessions.contains(&self.bank.block_session(key))
            {
                continue;
            }
            kv_keys.push(key);
            kv_paths.push(path);
            freed = freed.saturating_add(kv_block);
        }
        if !kv_keys.is_empty() {
            let removed = crate::mem::disk_io::remove_files(kv_paths).await;
            let n = self.bank.kv_disk_commit_evict(&kv_keys);
            owl_shared::log_info!(
                "store",
                "关停腾盘:逐 {} 个旧 KV 文件 / 出账 {} MiB（删成功 {}）",
                kv_keys.len(),
                n >> 20,
                removed
            );
        }

        // KV 不够再逐**未入选**快照。快照是可重算加速面；入选会话的
        // 快照与其 KV 同生共死，绝不能在这里单边删。
        if freed < need_bytes {
            let snap_plan = self
                .bank
                .snap_disk_plan_evict_sessions(usize::MAX, &[], &[])?;
            let mut snap_keys = Vec::new();
            let mut snap_paths = Vec::new();
            for (key, path) in snap_plan.victims {
                if freed >= need_bytes {
                    break;
                }
                let sid = self
                    .bank
                    .snap_session(key)
                    .map(|(session, _)| session)
                    .unwrap_or(0);
                if protect_sessions.contains(&sid) || protect_snaps.contains(&key) {
                    continue;
                }
                snap_keys.push(key);
                snap_paths.push(path);
                freed = freed.saturating_add(snap_block);
            }
            if !snap_keys.is_empty() {
                let removed = crate::mem::disk_io::remove_files(snap_paths).await;
                let n = self.bank.snap_disk_commit_evict(&snap_keys)?;
                owl_shared::log_info!(
                    "store",
                    "关停腾盘:逐 {} 张旧快照 / 出账 {} MiB（删成功 {}）",
                    snap_keys.len(),
                    n >> 20,
                    removed
                );
            }
        }
        Ok(freed)
    }

    /// **关停刷盘需要的新快照字节**（只数尚未在盘的 Durable 锚点）。
    ///
    /// `checkpoint_session_kv` 先写 KV、后写快照；若只按 KV 字节预占，
    /// 快照最后一刻仍会撞盘满，留下“有 KV 无 GDN”的不可复用前缀。
    fn shutdown_snap_bytes_needed(&self, prefix: &[owl_store::ChainHash]) -> usize {
        if !self.bank.snap_disk_enabled() {
            return 0;
        }
        let n = prefix
            .iter()
            .filter(|h| {
                let key = owl_store::SnapKey::at_boundary(**h);
                self.bank.snap_durability(key) == Some(owl_store::SnapDurability::Durable)
                    && self.bank.snap_locate(key) != Some(owl_store::Tier::Disk)
            })
            .count();
        n.saturating_mul(self.bank.snap_file_bytes())
    }

    /// 关停刷盘的整链身份（仅 `plan_checkpoint_kv` 返回 `None` 时用：
    /// 全链已在盘 ⇒ 仍要把链放进保护面，避免后面的更老会话把它逐掉）。
    fn shutdown_chain_hashes(
        &self,
        tokens: &[u32],
        tags: &[owl_store::BlockTag],
        page: usize,
    ) -> Vec<owl_store::ChainHash> {
        let page = page.max(1);
        let full = tokens.len() / page;
        let mut parent = owl_store::ChainHash::new(0);
        let mut chain = Vec::with_capacity(full);
        for (i, block) in tokens.chunks(page).take(full).enumerate() {
            parent = owl_store::hash_block(parent, block, tags.get(i).copied().unwrap_or(0));
            chain.push(parent);
        }
        chain
    }

    /// **优雅关停刷盘**（2026-11-27 用户裁决）：把当前所有会话已算出的 KV
    /// **全量**复制到磁盘层，而不是等空闲 checkpoint 的 64 MiB/5s 小步。
    ///
    /// 为什么需要：常规 checkpoint 是节流的小步复制，长会话 210k 需 ~4.5 min
    /// 才铺满；进程收到 SIGTERM 时若直接收摊，GPU/宿主里的 KV 会随进程消失，
    /// 下次只能冷 prefill（实测 150s）。关停路径没有下一拍，必须一次把
    /// 仍驻留的连续前缀写盘。
    ///
    /// **取舍（2026-12-02）**：先按最近触达会话排序；单会话先算
    /// “KV + 未落盘 Durable 快照”所需字节，盘不够时只逐**未入选**会话的
    /// 旧 KV/快照；整条装不下时**取能配对的最长连续前缀**，连一块都
    /// 放不下才整段跳过（它的 GPU/宿主内容随进程退出）。这样盘上是可复用
    /// 的 KV+GDN 对，而不是“旧盘 KV 不动、新会话一块写不进”。
    pub(crate) async fn flush_kv_on_shutdown<D: owl_iface::contract::DeviceClient>(
        &mut self,
        device: &mut crate::running::DeviceSet<D>,
        ingress: &crate::running::Ingress,
    ) -> Result<()> {
        if !self.bank.disk_enabled() {
            return Ok(());
        }
        let ledger0 = self.bank.kv_ledger_brief();
        owl_shared::log_debug!(
            "kv-move",
            "shutdown-flush begin sessions={} disk_kv={} disk_snap={} | {}",
            self.bank.session_count(),
            self.bank.disk_used_bytes(),
            self.bank.snap_disk_used_bytes(),
            ledger0
        );
        let page = device.dev.pool.geom.page.max(1);
        // 先快照出 (id, tokens, tags, last_use)，避免跨 await 持会话借用。
        // **活跃 turn 的 prompt 前缀不在 `sessions.tokens` 里**（tokens 要
        // turn 收口才提交）⇒ 关停在 prefill 中途时必须从 `ActiveTurn.fed`
        // 取已算前缀，否则会像 2026-11-27 实测那样“0 会话 / 0 块”。
        let mut items: Vec<(u64, Vec<u32>, Vec<owl_store::BlockTag>, u64)> = Vec::new();
        // GDN 快照开启时，KV 只能刷到“最后一个持久快照边界”；没有快照
        // 的 KV 是不可复用的垃圾（2026-11-27 8G 实测 KV 7.8G 只换回 4k）。
        let snap_gate = device.snap_capacity() > 0;
        for a in ingress.active_slice() {
            let mut fed = a.fed.min(a.prompt_ids.len());
            if snap_gate {
                fed = fed.min(a.last_snap_at.unwrap_or(0));
            }
            if fed == 0 {
                continue;
            }
            let tags = crate::img_evict::block_tags_pos(fed, page, &a.img_spans, &a.positions);
            items.push((
                a.session_id,
                a.prompt_ids[..fed].to_vec(),
                tags,
                u64::MAX, // 活跃 turn 最先刷
            ));
        }
        let active_ids: std::collections::HashSet<u64> = ingress
            .active_slice()
            .iter()
            .map(|a| a.session_id)
            .collect();
        items.extend(
            self.bank
                .iter_sessions()
                .filter(|s| !s.tokens.is_empty() && !active_ids.contains(&s.id))
                .map(|s| {
                    // 每个会话用自己的最后一个持久快照，而不是“最新会话”的。
                    let limit = if snap_gate {
                        s.msg_snaps
                            .iter()
                            .zip(s.msg_snap_keys.iter())
                            .rev()
                            .find_map(|(at, key)| key.map(|_| *at))
                            .or(s.tail_at)
                            .unwrap_or(0)
                    } else {
                        s.tokens.len()
                    };
                    let limit = limit.min(s.tokens.len());
                    let tags = crate::img_evict::block_tags_pos(
                        limit,
                        page,
                        &s.img_spans,
                        &s.positions[..limit.min(s.positions.len())],
                    );
                    (s.id, s.tokens[..limit].to_vec(), tags, s.last_use)
                }),
        );
        items.sort_by_key(|it| std::cmp::Reverse(it.3));
        let disk_budget = self
            .bank
            .kv_disk_budget_bytes()
            .max(self.bank.snap_disk_budget_bytes())
            .max(1);
        let mut protect_sessions = ingress.active_session_ids();
        // **已成功刷盘的整链**：盘层 KV 的 `session_of` 在 adopt/spill 后可能
        // 退化到 0，不能只靠 session id 保护；链集合才是关停取舍的真实边界。
        let mut protected_chains: Vec<Vec<owl_store::ChainHash>> = Vec::new();
        let t0 = std::time::Instant::now();
        let mut total_blocks = 0usize;
        let mut total_bytes = 0usize;
        let mut first_err: Option<ModelError> = None;
        let n = items.len();
        for (sid, tokens, tags, _) in items {
            // 设备有 GDN 快照但快照盘层没接线：KV 单独落盘不可复用
            // （`reuse_face` 要求尾边界有状态快照），不制造假持久化。
            if snap_gate && !self.bank.snap_disk_enabled() {
                owl_shared::log_warn!(
                    "store",
                    "优雅关停跳过 session={sid:#x}: 设备有 GDN 快照但快照盘层未接线（KV 不能单独持久化）"
                );
                continue;
            }
            // 当前会话先入保护面：腾盘只为它让路，不允许反过来逐它。
            protect_sessions.push(sid);
            let plan = match self.bank.plan_checkpoint_kv(&tokens, &tags, usize::MAX) {
                Ok(p) => p,
                Err(e) => {
                    protect_sessions.pop();
                    if first_err.is_none() {
                        first_err = Some(e.into());
                    }
                    continue;
                }
            };
            let Some(plan) = plan else {
                // 整链已在盘 ⇒ 没有新块要写，但它仍是“已入选”的资产；
                // 不放进保护面就会被后面的更老会话逐掉。
                let chain = self.shutdown_chain_hashes(&tokens, &tags, page);
                if !chain.is_empty() {
                    protected_chains.push(chain);
                } else {
                    protect_sessions.pop();
                }
                continue;
            };
            let kv_blocks = plan.dev.len() + plan.host.len();
            if kv_blocks == 0 {
                protect_sessions.pop();
                continue;
            }
            // **盘池装不下整条时取“能放下的最长连续前缀”**，而不是整段
            // 跳过：旧实现 `need > budget ⇒ skip` 会让 6 块的新会话在 5 块
            // 的盘池上一块也不写，重启后仍只命中更老的会话。
            // 前缀长度还要给成对的 Durable 快照留字节：从满链向下收，
            // 直到 `KV + 快照` 同时装进盘池。
            let mut take = kv_blocks.min((disk_budget / plan.block_bytes).max(1));
            let mut kv_bytes;
            let mut snap_bytes;
            loop {
                let end = (plan.already_on_disk + take).min(plan.chain.len());
                snap_bytes = self.shutdown_snap_bytes_needed(&plan.chain[..end]);
                kv_bytes = take.saturating_mul(plan.block_bytes);
                if kv_bytes.saturating_add(snap_bytes) <= disk_budget || take == 0 {
                    break;
                }
                take -= 1;
            }
            if take == 0 {
                owl_shared::log_warn!(
                    "store",
                    "优雅关停跳过 session={sid:#x}: 连一块 KV + 配对快照都装不下（盘池 {} MiB）",
                    disk_budget >> 20
                );
                protect_sessions.pop();
                continue;
            }
            // **KV 必须覆盖最后一个 Durable 快照边界**：GQD/Attention 的
            // 复用面从尾边界往回找锚点；只写前半截 KV、没有锚点 = 不可复用。
            // 盘池只够更短前缀时，宁可整段跳过（GPU/宿主随进程退出），
            // 也不留下“有 KV 无 GDN”的假持久化。
            if self.bank.snap_disk_enabled() {
                let last_durable = plan
                    .chain
                    .iter()
                    .enumerate()
                    .rev()
                    .find(|(_, h)| {
                        self.bank
                            .snap_durability(owl_store::SnapKey::at_boundary(**h))
                            == Some(owl_store::SnapDurability::Durable)
                    })
                    .map(|(i, _)| i + 1)
                    .unwrap_or(0);
                if last_durable == 0 || plan.already_on_disk.saturating_add(take) < last_durable {
                    owl_shared::log_warn!(
                        "store",
                        "优雅关停跳过 session={sid:#x}: 可写前缀 {} 块未覆盖最后一个 Durable 快照边界 {} 块（不写无 GDN 的 KV）",
                        plan.already_on_disk.saturating_add(take),
                        last_durable
                    );
                    protect_sessions.pop();
                    continue;
                }
            }
            if take < kv_blocks {
                owl_shared::log_warn!(
                    "store",
                    "优雅关停裁剪 session={sid:#x}: {}/{} 块（盘池 {} MiB；保留最长可配对前缀）",
                    take,
                    kv_blocks,
                    disk_budget >> 20
                );
            }
            let need = kv_bytes.saturating_add(snap_bytes);
            let mut protect_chain: std::collections::HashSet<owl_store::ChainHash> =
                protected_chains.iter().flatten().copied().collect();
            protect_chain.extend(plan.chain.iter().copied());
            let mut protect_snaps: std::collections::HashSet<owl_store::SnapKey> = protected_chains
                .iter()
                .flatten()
                .map(|h| owl_store::SnapKey::at_boundary(*h))
                .collect();
            protect_snaps.extend(
                plan.chain
                    .iter()
                    .map(|h| owl_store::SnapKey::at_boundary(*h)),
            );
            let used = self
                .bank
                .disk_used_bytes()
                .saturating_add(self.bank.snap_disk_used_bytes());
            let free = disk_budget.saturating_sub(used);
            if free < need {
                match self
                    .evict_disk_for_shutdown(
                        &protect_sessions,
                        &protect_chain,
                        &protect_snaps,
                        need - free,
                    )
                    .await
                {
                    Ok(freed) if free.saturating_add(freed) >= need => {}
                    Ok(freed) => {
                        owl_shared::log_warn!(
                            "store",
                            "优雅关停跳过 session={sid:#x}: 腾盘后仍短 {} MiB（free {} + 腾 {} < 需 {}）",
                            (need - free - freed) >> 20,
                            free >> 20,
                            freed >> 20,
                            need >> 20
                        );
                        protect_sessions.pop();
                        continue;
                    }
                    Err(e) => {
                        owl_shared::log_warn!(
                            "store",
                            "优雅关停腾盘失败(session={sid:#x}，跳过): {e}"
                        );
                        if first_err.is_none() {
                            first_err = Some(e);
                        }
                        protect_sessions.pop();
                        continue;
                    }
                }
            }
            match self
                .checkpoint_session_kv(
                    device,
                    &tokens,
                    &tags,
                    kv_bytes.max(plan.block_bytes),
                    &protect_sessions,
                )
                .await
            {
                Ok(st) => {
                    protected_chains.push(plan.chain.clone());
                    total_blocks += st.blocks();
                    total_bytes += st.bytes;
                    if st.blocks() > 0 {
                        owl_shared::log_info!(
                            "store",
                            "优雅关停刷盘:session={sid:#x} 写 {} 块 / {} MiB（设备 {} · 宿主 {}）",
                            st.blocks(),
                            st.bytes >> 20,
                            st.dev_blocks,
                            st.host_blocks
                        );
                        owl_shared::log_debug!(
                            "kv-move",
                            "shutdown-flush session={sid:#x} blocks={} dev={} host={} disk_kv={} disk_snap={}",
                            st.blocks(),
                            st.dev_blocks,
                            st.host_blocks,
                            self.bank.disk_used_bytes(),
                            self.bank.snap_disk_used_bytes()
                        );
                    }
                }
                Err(e) => {
                    protect_sessions.pop();
                    owl_shared::log_warn!(
                        "store",
                        "优雅关停刷盘失败(session={sid:#x}，继续其它会话): {e}"
                    );
                    if first_err.is_none() {
                        first_err = Some(e);
                    }
                }
            }
        }
        self.host.flush_disk().await;
        owl_shared::log_info!(
            "store",
            "优雅关停刷盘完成:{} 会话 / {} 块 / {} MiB in {:?}",
            n,
            total_blocks,
            total_bytes >> 20,
            t0.elapsed()
        );
        owl_shared::log_debug!(
            "kv-move",
            "shutdown-flush end sessions={} blocks={} bytes={} disk_kv={} disk_snap={} | {} -> {}",
            n,
            total_blocks,
            total_bytes,
            self.bank.disk_used_bytes(),
            self.bank.snap_disk_used_bytes(),
            ledger0,
            self.bank.kv_ledger_brief()
        );
        match first_err {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }

    /// **把已 checkpoint 前缀里的所有 Durable 锚点落盘**(2026-11-01)。
    ///
    /// 为什么不能只落尾:`reuse_face` 要求复用面的**尾边界有快照**,
    /// 而它从命中面尾部往回走到最近一个在场锚点 —— 只有尾锚点时复用面
    /// 会被削到口径之外(实测 3072 → 1398 块)。逐边界落盘 ⇒ 每个
    /// 页对齐的锚点都能当复用点。
    ///
    /// 顺序:自尾向头(近端优先,盘配额先给最近用得上的);
    /// 配额到顶即停(`spill_snap_to_disk` 返回 false),不静默扩容。
    pub(crate) async fn checkpoint_prefix_snaps<D: owl_iface::contract::DeviceClient>(
        &mut self,
        device: &mut crate::running::DeviceSet<D>,
        prefix: &[owl_store::ChainHash],
        protect_sessions: &[u64],
    ) -> Result<bool> {
        use owl_store::SnapDurability;
        use owl_store::Tier;
        if !self.bank.snap_disk_enabled() {
            return Ok(false);
        }
        let mut any = false;
        for h in prefix.iter().rev() {
            let key = owl_store::SnapKey::at_boundary(*h);
            if self.bank.snap_durability(key) != Some(SnapDurability::Durable) {
                continue;
            }
            let moved = match self.bank.snap_locate(key) {
                Some(Tier::Disk) => true, // 已在盘(=可当复用点)
                Some(Tier::Host) => {
                    let bank = &mut self.bank;
                    crate::mem::disk_runtime::spill_snap(
                        bank,
                        self.host.disk_mut(),
                        key,
                        protect_sessions,
                    )
                    .await?
                }
                Some(Tier::Gpu) => {
                    let Some(slot) = device.dev.pool.snap_slot_of(key) else {
                        continue;
                    };
                    self.snap_offload(device, key, slot).await?;
                    device.dev.pool.snap_clear_slot(slot);
                    if let Some(pr) = device.peer.as_mut() {
                        pr.pool.snap_clear_slot(slot);
                    }
                    let bank = &mut self.bank;
                    crate::mem::disk_runtime::spill_snap(
                        bank,
                        self.host.disk_mut(),
                        key,
                        protect_sessions,
                    )
                    .await?
                }
                None => continue, // 已被取代/逐出
            };
            if moved {
                any = true;
            } else {
                // 配额到顶(或该张已不 Durable)⇒ 近端已尽力,停
                owl_shared::log_info!(
                    "store",
                    "锚点落盘在边界 {:?} 停(盘配额到顶,前缀里其余锚点下次再落)",
                    h
                );
                break;
            }
        }
        Ok(any)
    }
}
