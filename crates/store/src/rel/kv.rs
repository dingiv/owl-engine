//! `Rel` 的 KV 腿（块身份 / 前缀命中 / 宿主与设备搬运计划）。
//!
//! 只做 store 侧账与描述；真正的 swap/drop 在 engine。

use super::*;

/// 载体 → 层（设备槽 = GPU，宿主 = Host，盘 = Disk）。
fn tier_of_carrier(c: Carrier) -> Tier {
    match c {
        Carrier::Device(_) => Tier::Gpu,
        Carrier::Host => Tier::Host,
        Carrier::Disk => Tier::Disk,
    }
}

impl Rel {
    // ---------------------------------------------------------------------
    // KV 腿语义面（store 内部字段私有；engine 只调这些方法）
    // ---------------------------------------------------------------------

    /// 注册 target 腿的设备布局（boot 一次）。
    pub fn attach_pool(&mut self, layout: PoolLayout) -> StoreResult<u64> {
        self.leg.attach_pool(layout)
    }

    /// 单块 token 数（页宽）。
    pub fn block_tokens(&self) -> usize {
        self.leg.block_tokens()
    }

    /// 单槽字节（目标腿几何）。
    pub fn slot_bytes(&self) -> usize {
        self.leg.slot_bytes()
    }

    /// 设备侧实占字节。
    pub fn occupied_bytes(&self) -> usize {
        self.leg.occupied_bytes()
    }

    /// 可移动（缓存）字节。
    pub fn movable_bytes(&self) -> usize {
        self.leg.movable_bytes()
    }

    /// 可直接 Drop 的设备叶字节（T1 可执行账；不含共享前缀）。
    pub fn evictable_leaf_bytes(&self) -> usize {
        self.leg.evictable_leaf_bytes()
    }

    /// 整枝塌缩可执行上界字节（T1 可执行账；叶→分叉点去重）。
    pub fn executable_bytes(&self) -> usize {
        self.leg.executable_bytes()
    }

    /// 设备 KV 空闲槽数。
    pub fn slots_free(&self) -> usize {
        self.leg.slots_free()
    }

    /// 设备 KV 总槽数。
    pub fn slots_total(&self) -> usize {
        self.leg.slots_total()
    }

    /// 槽引用数（0 = 槽空；>0 = 被链/表持有）。
    pub fn slot_refs(&self, slot: u32) -> u32 {
        self.leg.slot_refs(slot)
    }

    /// 内容树条目数。
    pub fn tree_len(&self) -> usize {
        self.leg.tree_len()
    }

    /// 内容树容量上限。
    pub fn tree_cap(&self) -> usize {
        self.leg.tree_cap()
    }

    /// KV 腿统计（host 块/命中/搬运）。
    pub fn kv_stats(&self) -> KvStats {
        self.leg.kv_stats()
    }

    /// 宿主层是否有该链内容。
    pub fn host_contains(&self, chain: ChainHash) -> bool {
        self.leg.host_contains(chain)
    }

    /// 只读宿主副本（checkpoint 的复制语义；不搬内容）。
    pub fn host_block(&self, chain: ChainHash) -> Option<&HostBlock> {
        self.leg.host_block(chain)
    }

    /// 宿主让位计数（执行面兜底真删的块数）。
    pub fn host_relief_blocks(&self) -> u64 {
        self.leg.host_relief_blocks()
    }

    /// 宿主层是否启用。
    pub fn host_enabled(&self) -> bool {
        self.leg.host_enabled()
    }

    /// 宿主层空闲块数（共享预算锁中毒 ⇒ `Invariant`，F7）。
    pub fn host_free_slots(&self) -> StoreResult<usize> {
        self.leg.host_free_slots()
    }

    /// 宿主层总块数。
    pub fn host_total_slots(&self) -> usize {
        self.leg.host_total_slots()
    }

    /// 宿主层预算字节（0 = 关层）。
    pub fn host_budget_bytes(&self) -> usize {
        self.leg.host_budget_bytes()
    }

    /// **宿主满时可先溢写到磁盘的块**（只出账；I/O 由 engine 的 `spill_kv` 执行）。
    ///
    /// 保护集内的块不会出现在候选里；返回顺序 = 最冷链尾向内。
    pub fn host_spill_candidates(&self, protect: &[ChainHash], limit: usize) -> Vec<ChainHash> {
        self.leg.host_spill_candidates(protect, limit)
    }

    /// **共享宿主池对 KV 的可用字节**（含本腿空转缓冲；快照占用已扣除）。
    pub fn host_available_bytes(&self) -> StoreResult<usize> {
        Ok(self
            .leg
            .host_free_slots()?
            .saturating_mul(self.leg.host_slot_bytes()))
    }

    /// 整链块身份（根 → tail）。
    pub fn chain_blocks(&self, tail: ChainHash) -> Vec<ChainHash> {
        self.leg.chain_blocks(tail)
    }

    /// 链尾最后 `max_blocks` 个设备块（Host 尾段票）。
    pub fn tail_device_blocks(&self, tail: ChainHash, max_blocks: usize) -> Vec<ChainHash> {
        self.leg.tail_device_blocks(tail, max_blocks)
    }

    /// 链当前载体（设备槽/宿主/磁盘）。
    ///
    /// **盘层也是 store 的事实**：树的 `slot = None` 只说明“不在设备”，
    /// 还要问 `DiskTier` 才能区分 Host / Disk（checkpoint 的复制语义下
    /// 可能两份都在，此时优先 Host —— 运行期可直读，盘只是备份）。
    /// 批量刷新链块新鲜度（session-local 命中后调用）。
    pub fn touch_chains(&mut self, chains: &[ChainHash]) {
        self.leg.touch_chains(chains);
    }

    pub fn carrier_of(&self, chain: ChainHash) -> StoreResult<Carrier> {
        let c = self.leg.carrier_of(chain)?;
        if matches!(c, Carrier::Host)
            && !self.leg.host_contains(chain)
            && self.kv_disk_contains(chain)
        {
            return Ok(Carrier::Disk);
        }
        Ok(c)
    }

    /// **规划 A 设备 ↔ B 宿主 swap**（只读；engine 执行 I/O）。
    ///
    /// 取 `min(out.len(), incoming.len())` 对；A 必须是 cache 独占设备块，
    /// B 必须在宿主。目标槽 = A 的原槽，槽引用数全程保持 1。
    pub fn plan_swap_kv(
        &self,
        out: &[ChainHash],
        incoming: &[ChainHash],
    ) -> StoreResult<crate::rel::SwapKvPlan> {
        let n = out.len().min(incoming.len());
        let mut plan = crate::rel::SwapKvPlan::default();
        if n == 0 {
            return Ok(plan);
        }
        for h in out.iter().take(n) {
            let Carrier::Device(slot) = self.carrier_of(*h)? else {
                return Err(StoreError::Busy(format!("swap 换出块 {h:?} 不在设备层")));
            };
            if self.leg.slot_refs(slot) != 1 {
                return Err(StoreError::Busy(format!(
                    "swap 换出块 {h:?}(槽 {slot})仍被 {} 个持有者引用",
                    self.leg.slot_refs(slot)
                )));
            }
            plan.out.push((*h, slot));
        }
        for (h, (_, slot)) in incoming.iter().take(n).zip(plan.out.iter()) {
            if matches!(self.carrier_of(*h), Ok(Carrier::Device(_))) {
                return Err(StoreError::Busy(format!("swap 换入块 {h:?} 仍有设备绑定")));
            }
            if !self.leg.host_contains(*h) {
                return Err(StoreError::Busy(format!("swap 换入块 {h:?} 不在宿主层")));
            }
            plan.incoming.push((*h, *slot));
        }
        plan.out_pieces = (0..self.leg.planes())
            .map(|p| crate::leg::out_pieces(&self.leg, &plan.out, p))
            .collect::<StoreResult<Vec<_>>>()?;
        plan.in_pieces = (0..self.leg.planes())
            .map(|p| crate::leg::in_pieces(&self.leg, &plan.incoming, 0, p))
            .collect::<StoreResult<Vec<_>>>()?;
        Ok(plan)
    }

    /// **提交 swap**：A 落宿主、B 绑 A 的槽；槽引用数不增不减。
    pub fn commit_swap_kv(
        &mut self,
        out: &[(ChainHash, u32)],
        incoming: &[ChainHash],
        out_host: crate::host::SlotTable,
        in_host: crate::host::SlotTable,
    ) -> StoreResult<()> {
        self.leg.commit_swap(out, incoming, out_host, in_host)
    }

    /// 链所属会话（0 = 无主；仅诊断）。
    pub fn session_of(&self, chain: ChainHash) -> u64 {
        self.leg.session_of(chain)
    }

    /// **链上分叉节点的边界偏移**（token offset，页对齐）。
    pub fn fork_boundaries(&self, tail: ChainHash, page: usize) -> Vec<usize> {
        self.leg.fork_boundaries(tail, page)
    }

    /// **快照布局**（纯函数；规则与容量由调用方从账本取好后喂入）。
    pub fn plan_snap_layout(
        &self,
        input: &crate::snap_plan::SnapPlanInput<'_>,
    ) -> crate::snap_plan::SnapPlan {
        crate::snap_plan::plan(&self.snap_plan, input)
    }

    /// 链深度（块数）。
    pub fn depth_of(&self, chain: ChainHash) -> usize {
        self.leg.depth_of(chain)
    }

    /// 链尾内容身份（纯文本链）。
    pub fn tail_hash(&self, tokens: &[u32], full_blocks: usize) -> Option<ChainHash> {
        self.leg.tail_hash(tokens, full_blocks)
    }

    /// 链尾内容身份（带逐块多模态指纹）。
    pub fn tail_hash_tagged(
        &self,
        tokens: &[u32],
        full_blocks: usize,
        tags: &[crate::kv::BlockTag],
    ) -> Option<ChainHash> {
        self.leg.tail_hash_tagged(tokens, full_blocks, tags)
    }

    /// 槽引用 +1（前缀复用/回灌绑定）。
    pub fn incref(&mut self, slot: u32) -> StoreResult<()> {
        self.leg.incref(slot)
    }

    /// 槽引用 -1（表归还/逐出）。
    pub fn decref(&mut self, slot: u32) -> StoreResult<()> {
        self.leg.decref(slot)
    }

    /// 设置链的会话归属（0 = 无主）。
    pub fn set_chain_owner(&mut self, session: u64, chains: &[ChainHash]) {
        self.leg.set_owner(session, chains);
    }

    /// 登记一条由指定会话持有的链（带逐块多模态指纹）。
    pub fn register_chain_owned_tagged(
        &mut self,
        tokens: &[u32],
        table: &[u32],
        session: u64,
        tags: &[crate::kv::BlockTag],
    ) -> StoreResult<CacheUpdate> {
        self.leg
            .register_chain_owned_tagged(tokens, table, session, tags)
    }

    /// 从宿主层取走内容（溢写/下沉）。
    pub fn host_take(&mut self, chain: ChainHash) -> StoreResult<HostBlock> {
        self.leg.host_take(chain)
    }

    /// 把内容放回宿主层（溢写失败回滚/回填）。
    pub fn host_put(&mut self, chain: ChainHash, buf: HostBlock) -> StoreResult<()> {
        self.leg.host_put(chain, buf)
    }

    /// **TP peer 平面布局**（boot 一次；两 rank 各一套 PieceSpec）。
    pub fn attach_pool_peer(&mut self, layout: PoolLayout) -> StoreResult<u64> {
        self.leg.attach_pool_peer(layout)
    }

    /// 增量登记一条链（父链之后追加块；带逐块多模态指纹）。
    pub fn register_chain_inc_tagged(
        &mut self,
        parent0: ChainHash,
        blocks: &[(&[u32], u32)],
        tags: &[crate::kv::BlockTag],
    ) -> StoreResult<CacheUpdate> {
        self.leg.register_chain_inc_tagged(parent0, blocks, tags)
    }

    /// 制定回灌计划（宿主 → 设备；纯 host，零 I/O）。
    pub fn plan_onload(&mut self, chains: &[ChainHash]) -> StoreResult<InPlan> {
        crate::leg::plan_onload(&mut self.leg, chains)
    }

    /// 回灌记账（搬运成功后）。
    pub fn commit_onload(
        &mut self,
        chains: &[ChainHash],
        slots: &[u32],
        table: SlotTable,
    ) -> StoreResult<Vec<u32>> {
        crate::leg::commit_onload(&mut self.leg, chains, slots, table)
    }

    /// 回灌回滚（搬运失败后）。不短路；返回第一处错误。
    pub fn abort_onload(&mut self, chains: &[ChainHash], slots: &[u32]) -> StoreResult<()> {
        crate::leg::abort_onload(&mut self.leg, chains, slots)
    }

    /// 制定只读拷贝计划（设备 → 宿主；纯 host，零 I/O）。
    pub fn plan_read_blocks(&mut self, chains: &[ChainHash]) -> StoreResult<ReadPlan> {
        crate::leg::plan_read_blocks(&mut self.leg, chains)
    }

    /// 归还只读计划的宿主缓冲（swap 回执的槽台）。
    pub fn recycle_read_plan(&mut self, table: SlotTable) {
        crate::leg::recycle_read_plan(&mut self.leg, table);
    }

    /// 换出记账（搬运成功后）。
    pub fn commit_offload(
        &mut self,
        blocks: &[(ChainHash, u32)],
        table: SlotTable,
    ) -> StoreResult<usize> {
        crate::leg::commit_offload(&mut self.leg, blocks, table)
    }

    /// 换出回滚（搬运失败后）。不短路；返回第一处错误。
    pub fn abort_offload(&mut self, blocks: &[(ChainHash, u32)]) -> StoreResult<()> {
        crate::leg::abort_offload(&mut self.leg, blocks)
    }

    /// **命中查询**(按身份;纯 host、零副作用 —— 律⑥)。
    ///
    /// 与 [`Self::match_prefix`] 二选一使用(两条查询路径各自记一次命中账;
    /// 同一次查询不要两条都调,否则计数双算)。
    pub fn probe(&mut self, id: PrefixId) -> StoreResult<RecallHit> {
        let kv_tier = self.kv_tier_of(id.chain)?;
        let snap_tier = self.snapshot.state.locate(id.snap_key());
        let hit = RecallHit {
            kv_tier,
            snap_tier,
            blocks: kv_tier.map_or(0, |_| self.leg.chain_len(id.chain)),
        };
        self.leg.note_probe(hit.kv_tier.is_some());
        self.snapshot.state.note_probe(hit.snap_tier.is_some());
        Ok(hit)
    }

    /// 块在 KV 腿的层（F8）：`Unknown`（不在账里）= `None`，这是查询的合法答案；
    /// 其余错误（账失衡等）**上抛**，不许被 `.ok()` 映成“不在”。
    fn kv_tier_of(&self, chain: ChainHash) -> StoreResult<Option<Tier>> {
        match self.carrier_of(chain) {
            Ok(c) => Ok(Some(tier_of_carrier(c))),
            Err(StoreError::Unknown(_)) => Ok(None),
            Err(e) => Err(e),
        }
    }

    /// **前缀复用面**（单源；engine 的 submit / step_need / scheduler 共用）。
    ///
    /// 返回 `(m, dev)`：
    /// - `m` = **可复用块数**（完全对齐保留末块重算；边界快照不在场则降一）；
    /// - `dev` = 其中**设备已驻留**的块数（换入时不占新槽）。
    ///
    /// host 命中的块虽“命中”，回灌时照样要设备槽 ⇒ 需求侧只能减 `dev`，
    /// 不能减 `m`。这条判据住在 store，engine 只消费结果。
    pub fn reuse_face(
        &self,
        hit: &ChainHit,
        recall: &RecallHit,
        prompt_len: usize,
        page: usize,
    ) -> (usize, usize) {
        let mut m = hit.matched_blocks;
        // **载体在场校验**（2026-11-26 盘层幽灵防复发）：内容树命中不代表
        // 内容还在。账说 Host 但宿主表没有（旧盘池跨重启的典型幽灵）⇒
        // 后面 `plan_onload` 会以 `块 … 不在宿主层` 把整个 turn 杀掉。
        // 这里逐块向后截断到最后一个“真的能取到”的边界：Device/Host/Disk
        // 任一在场即可；缺失就当 cache miss，让调度从该边界重算。
        // O(m) 哈希查表，命中面通常全在场（第一轮就 break）。
        let matched_raw = m;
        // 从尾向头找**第一个缺失载体**；命中面全在场时 cut=None，m 不变。
        // 缺失点 idx ⇒ 只能复用 [0, idx)，idx 及其后全部重算。
        let mut scan = m;
        let mut cut = None;
        while scan > 0 {
            let idx = scan - 1;
            let h = hit.hashes[idx];
            // 设备槽已绑 = 内容在池（最热路径，零查表）。
            // 非设备格必须真的在 Host 或 Disk：账说 Host 但宿主表没有，
            // 就是旧盘池跨重启留下的幽灵；这里截掉，按 cache miss 重算。
            let present =
                hit.slots[idx].is_some() || self.host_contains(h) || self.kv_disk_contains(h);
            if !present {
                cut = Some(idx);
                break;
            }
            scan -= 1;
        }
        if let Some(cut) = cut {
            m = cut;
            owl_shared::log_warn!(
                "store",
                "前缀复用载体缺失:命中 {matched_raw} 块，截到 {m} 块（第 {cut} 块载体不在 Device/Host/Disk 任一实层；按 cache miss 重算）"
            );
        }
        let tail = matched_raw;
        if m > 0 && m.saturating_mul(page) == prompt_len {
            m -= 1; // 完全对齐保留末块重算（非空 prefill）
        }
        // **无状态模型**（纯 attention，没有 GDN 递推态）：页边界自洽，
        // 不需要快照作为恢复点。Spark-X2.6 这类模型 `row_bytes()==0`，
        // 若仍走下面的快照裁剪会被结构性裁到 0（`cached_tokens` 恒 0）。
        if self.state_free() {
            let dev = hit.slots[..m].iter().filter(|s| s.is_some()).count();
            return (m, dev);
        }
        if m > 0
            && m == tail
            && recall.snap_tier.is_some()
            && self.snap_carrier_present(SnapKey::at_boundary(hit.hashes[m - 1]))
        {
            let dev = hit.slots[..m].iter().filter(|s| s.is_some()).count();
            return (m, dev);
        }
        while m > 0 {
            if self.snap_carrier_present(SnapKey::at_boundary(hit.hashes[m - 1])) {
                break;
            }
            m -= 1; // 无快照/快照载体缺失的边界不可复用（GDN 态对不上）
        }
        let dev = hit.slots[..m].iter().filter(|s| s.is_some()).count();
        (m, dev)
    }

    /// 快照边界是否**真的可取**（内容在 Device/Host/Disk 实层）。
    /// `state.locate` 只是账；旧盘池跨重启会留下“账说 Host/Disk、内容已不在”
    /// 的幽灵快照，后续 `snap_ensure_resident` 会响亮失败。
    fn snap_carrier_present(&self, key: SnapKey) -> bool {
        match self.snapshot.state.locate(key) {
            Some(Tier::Gpu) => true,
            Some(Tier::Host) => self.snap_host_contains(key),
            Some(Tier::Disk) => self.snap_disk_contains(key),
            None => false,
        }
    }

    /// **按 token 命中查询**(engine L1 的第一跳):逐块内容匹配,回块链 + 绑定。
    ///
    /// 未绑定的格(`slot = None`)= 内容在宿主层,调用方须在**段边界**回灌
    /// (律③)—— 本方法自身不做设备动作。
    pub fn match_prefix(&mut self, tokens: &[u32]) -> StoreResult<(ChainHit, RecallHit)> {
        self.match_prefix_tagged(tokens, &[])
    }

    /// 同 [`Self::match_prefix`],但带**逐块多模态指纹**(图像内容;图像链的唯一
    /// 正确入口 —— 见 `KvStore::match_prefix_tagged`)。
    pub fn match_prefix_tagged(
        &mut self,
        tokens: &[u32],
        tags: &[crate::kv::BlockTag],
    ) -> StoreResult<(ChainHit, RecallHit)> {
        let m = self.leg.match_prefix_tagged(tokens, tags)?;
        let tail = m.hashes.last().copied();
        let kv_tier = match tail {
            Some(t) => self.kv_tier_of(t)?,
            None => None,
        };
        let snap_tier = tail.and_then(|t| self.snapshot.state.locate(SnapKey::at_boundary(t)));
        let hit = RecallHit {
            kv_tier,
            snap_tier,
            blocks: m.matched_blocks,
        };
        Ok((m, hit))
    }

    /// **整枝塌缩开关**(boot 一次;`[kvmem].bulk_drop_when_tier_full`)。
    pub fn set_bulk_drop_when_tier_full(&mut self, on: bool) {
        self.gate.bulk_drop_when_tier_full = on;
    }

    /// **整枝塌缩**(批量过期;见 [`KvStore::prune_branch`])。
    pub fn prune_branch(&mut self, tail: ChainHash, max_blocks: usize) -> StoreResult<usize> {
        self.leg.prune_branch(tail, max_blocks)
    }

    /// **整会话塌缩**（T4；见 [`KvStore::prune_session`]）。
    pub fn prune_session(&mut self, session: u64, max_blocks: usize) -> StoreResult<usize> {
        self.leg.prune_session(session, max_blocks)
    }

    /// **保留锚点前缀的整会话分支塌缩**（T4；见
    /// [`KvStore::prune_session_to_depth`]）。
    pub fn prune_session_to_depth(
        &mut self,
        session: u64,
        keep_blocks: usize,
        max_blocks: usize,
    ) -> StoreResult<usize> {
        self.leg
            .prune_session_to_depth(session, keep_blocks, max_blocks)
    }

    /// **从链尾向内连续可丢的设备块数**（不含宿主块；设备压力目标只认它）。
    pub fn droppable_tail_span(&self, tail: ChainHash) -> usize {
        self.leg.droppable_tail_span(tail)
    }

    /// **废弃链身份**(前缀无感删除的"改写即失效";见 `KvStore::drop_chain`)。
    pub fn drop_chain(&mut self, chain: ChainHash) -> StoreResult<bool> {
        self.leg.drop_chain(chain)
    }

    /// **仅无分支引用的叶可 Drop**（B5；共享叶返回 false）。
    pub fn drop_leaf_unowned(&mut self, chain: ChainHash) -> StoreResult<bool> {
        self.leg.drop_leaf_unowned(chain)
    }

    /// **登记一条前缀链**(turn 收口 L3):缓存取一份绑定引用,容量驱逐同步丢宿主副本。
    ///
    /// 只做 KV 腿;快照腿由 [`StateStore::return_row`] 登记(两腿独立 —— 裁决②)。
    pub fn register_chain(&mut self, tokens: &[u32], table: &[u32]) -> StoreResult<CacheUpdate> {
        self.leg.register_chain(tokens, table)
    }

    /// 同 [`Self::register_chain`],但带逐块多模态指纹(图像链的唯一正确入口)。
    pub fn register_chain_tagged(
        &mut self,
        tokens: &[u32],
        table: &[u32],
        tags: &[crate::kv::BlockTag],
    ) -> StoreResult<CacheUpdate> {
        self.leg.register_chain_tagged(tokens, table, tags)
    }

    /// **块表增长 = 消费 grant**(P0-4)。无 grant / 额度不足 = 结构化预算错,
    /// 不再靠“池里刚好有空槽”静默放行。
    pub fn ensure_for_len(
        &mut self,
        grant: ReservationId,
        table: &mut Vec<u32>,
        target_len: usize,
    ) -> StoreResult<()> {
        let page = self.leg.block_tokens().max(1);
        let need = target_len.div_ceil(page);
        let delta = need.saturating_sub(table.len());
        owl_shared::log_debug!(
            "kv-move",
            "rel-ensure target={target_len} page={page} need={need} table={} delta={delta} free={}",
            table.len(),
            self.leg.slots_free()
        );
        if delta == 0 {
            return Ok(());
        }
        let bytes = delta
            .checked_mul(self.leg.slot_bytes())
            .ok_or_else(|| StoreError::Budget("ensure_for_len: 字节溢出".into()))?;
        self.gate.reservations.consume(grant, delta, bytes)?;
        match self.leg.ensure_for_len(table, target_len) {
            Ok(()) => Ok(()),
            Err(e) => {
                // 分配失败 ⇒ 把刚消费的额度原样退回(账不能半截)
                if let Err(rb) = self.gate.reservations.refund(grant, delta, bytes) {
                    return Err(StoreError::Invariant(format!(
                        "ensure_for_len 分配失败后回滚 grant 失败:{rb}(原错误:{e})"
                    )));
                }
                Err(e)
            }
        }
    }

    /// **测试/旧装配专用**:不消费 grant 的纯分配口。
    #[cfg(test)]
    pub fn ensure_for_len_unreserved(
        &mut self,
        table: &mut Vec<u32>,
        target_len: usize,
    ) -> StoreResult<()> {
        self.leg.ensure_for_len(table, target_len)
    }

    /// 归还会话块表。
    pub fn release_table(&mut self, table: &mut Vec<u32>) -> StoreResult<()> {
        self.leg.release_table(table)
    }

    /// **批量回填的宿主预占**（2026-11-30 盘层幽灵修复）。
    ///
    /// 为什么必须批量保护：`fill_kv_window` 先一次性读回 N 块再交给
    /// `plan_onload`。逐块 `host_fill` 只保护"当前这一条链"，宿主满时会把
    /// **同一批里先落下的块**当成冷面逐掉；随后 `plan_onload` 按原清单取
    /// 宿主内容 ⇒ `身份未登记:块 … 不在宿主层`，整个 turn 被弃置。
    ///
    /// 本方法在**任何块落地之前**为整批腾位：保护集 = 本批全部链身份，
    /// 先逐宿主 KV 冷面，再逐宿主快照；仍不足则**预检失败**（不半落地）。
    /// 返回预占后的空闲槽数（≥ `slots`）。
    pub fn host_stage_reserve(
        &mut self,
        slots: usize,
        protect: &[ChainHash],
    ) -> StoreResult<usize> {
        if slots == 0 {
            return Ok(0);
        }
        self.leg.host_drop_free();
        let mut free = self.leg.host_free_slots()?;
        if free < slots {
            let short = slots - free;
            let dropped = self.leg.host_relieve(short, protect)?;
            if dropped > 0 {
                owl_shared::log_info!(
                    "store",
                    "宿主批量预占:逐最冷 {dropped} 块（需 {slots} 槽，保护本批 {} 条链）",
                    protect.len()
                );
            }
            self.leg.host_drop_free();
            free = self.leg.host_free_slots()?;
        }
        if free < slots {
            let before = free;
            let need_bytes = (slots - free).saturating_mul(self.leg.host_slot_bytes());
            let freed = self.evict_snap_host_bytes(need_bytes, &[])?;
            free = self.leg.host_free_slots()?;
            if freed > 0 {
                owl_shared::log_info!(
                    "store",
                    "宿主批量预占:快照让位 {:.1} MiB（需 {} 槽，现 {}→{} 槽）",
                    freed as f64 / 1048576.0,
                    slots,
                    before,
                    free
                );
            }
        }
        if free < slots {
            return Err(StoreError::Exhausted(format!(
                "宿主批量回填预占不足:需 {slots} 槽，现 {free} 槽；本批保护 {} 条链，宿主 KV/快照均无可逐面",
                protect.len()
            )));
        }
        owl_shared::metrics::with_metrics_store(|m| {
            m.counter_add("store.host.stage_reserve", 1, file!(), line!());
        });
        Ok(free)
    }

    /// **磁盘回填落宿主**(执行面兜底):宿主满 ⇒ 先逐最冷(保护本链)再放。
    ///
    /// 为什么不是裸 `host_put`:回填发生在 `plan_onload` **之前** —— 宿主满时
    /// 它同样会撞 `Exhausted`(与 offload 同一类洞)。保护面 = 本链(它正在被
    /// 回填,删掉就是自拆)。
    pub fn host_fill(&mut self, chain: ChainHash, buf: crate::host::HostBlock) -> StoreResult<()> {
        if self.leg.host_enabled() && self.leg.host_free_slots()? == 0 {
            let protect = self.leg.chain_blocks(chain);
            self.relieve_host_slots("host_fill", 1, &protect)?;
        }
        self.leg.host_put(chain, buf)
    }

    /// **宿主让位到 `need` 槽**（执行面兜底；F6：让位计数被消费，不再丢弃）。
    ///
    /// 顺序：先逐宿主 KV 冷块（保护 `protect`），仍差 ⇒ 再逐宿主快照字节。
    /// **不在这里提前判死**：`need` 对批量 / 逐块变体只是上界，提前拒会改掉原本能
    /// 成功的路径；让位后的**重试**（调用方的下一步）才是裁决，失败即 `Exhausted` 上抛。
    /// 0 让位（KV 0 块、快照 0 字节）= 状态未变，记 WARN，便于定位"计划乐观"。
    fn relieve_host_slots(
        &mut self,
        site: &str,
        need: usize,
        protect: &[ChainHash],
    ) -> StoreResult<()> {
        // 先把空转缓冲还给共享总账，再按**真实缺口**让位（多逐 = 白丢缓存）。
        self.leg.host_drop_free();
        let short = need.saturating_sub(self.leg.host_free_slots()?);
        if short == 0 {
            return Ok(());
        }
        let kv_dropped = self.leg.host_relieve(short, protect)?;
        self.leg.host_drop_free();
        let mut snap_freed = 0usize;
        let short = need.saturating_sub(self.leg.host_free_slots()?);
        if short > 0 {
            let need_bytes = short.saturating_mul(self.leg.host_slot_bytes());
            snap_freed = self.evict_snap_host_bytes(need_bytes, &[])?;
            self.leg.host_drop_free();
        }
        if kv_dropped == 0 && snap_freed == 0 {
            owl_shared::log_warn!(
                "store",
                "{site}:宿主无可让位面（KV 0 块、快照 0 字节），需 {need} 槽；交由重试裁决"
            );
        } else {
            owl_shared::log_info!(
                "store",
                "{site}:宿主让位 KV {kv_dropped} 块 / 快照 {snap_freed} 字节（需 {need} 槽）"
            );
        }
        Ok(())
    }

    /// **KV 链下沉计划**(engine 执行臂用;宿主满时**先逐最冷再重试**)。
    ///
    /// 与 `plan_capacity` 轮零同一条政策：最冷链尾向内削、保护面（本链）整条不动。
    /// 这口是**执行面兜底** —— 计划面已按宿主容量出票时通常一次成功；
    /// 盘写失败/账漂时不让 turn 硬崩（`ops.host_relief_blocks` 就是
    /// “计划曾经乐观/滞后”的指纹，engine 据此打点）。
    ///
    /// 宿主关层（0）= 旧行为：直接 `Exhausted`，不静默降级。
    pub fn plan_kv_offload(&mut self, tail: ChainHash) -> StoreResult<crate::leg::OutPlan> {
        match crate::leg::plan_offload(&mut self.leg, tail) {
            Ok(p) => Ok(p),
            Err(StoreError::Exhausted(why)) => {
                let Some(need) = self.leg.chain_dev_span(tail) else {
                    return Err(StoreError::Exhausted(why));
                };
                // 保护面 = 本链全部块（已在宿主的那些不能被“让位”删掉 ——
                // 否则搬完设备的块，链上缺一段，前缀永远拼不回来）
                let protect = self.leg.chain_blocks(tail);
                self.relieve_host_slots("plan_kv_offload", need, &protect)?;
                crate::leg::plan_offload(&mut self.leg, tail)
            }
            Err(e) => Err(e),
        }
    }

    /// **逐块下沉计划**（选择层生产路径;宿主满时**先逐最冷再重试**）。
    ///
    /// 与 [`Self::plan_kv_offload`]（链级）**同一条政策**：计划面负责经济性
    /// （`plan_capacity` 按宿主容量出票），执行面负责**活性**（计划乐观/滞后时
    /// 不许让 turn 硬崩）。
    ///
    /// 为什么必须有这一口（2026-10-28 W2）：KVMem 选择层的下沉是**逐块**的
    /// （`exec/coverage.rs` 每个边界踢出若干块），旧实现直呼
    /// `plan_offload_blocks` ⇒ 宿主被**别的会话的旧链**填满时 `lend_slots` 直接
    /// `Exhausted` ⇒ 整发 500。链级票当时已有 `plan_kv_offload` 兜底，逐块票
    /// 漏了 —— 两条路必须对称。
    ///
    /// `protect` = 本批要沉的链自己（它们的内容即将落宿主，让位时不能反手删掉
    /// 其中已在宿主的那几块，否则链上缺一段、前缀永远拼不回来）。
    pub fn plan_kv_offload_blocks(
        &mut self,
        chains: &[ChainHash],
    ) -> StoreResult<crate::leg::BlockOutPlan> {
        self.plan_kv_offload_blocks_scoped(chains, &[])
    }

    /// **带保护面的逐块下沉计划**：宿主满时让位只能动 `protect` 之外的块。
    ///
    /// `protect` = 当前请求实际要回灌的链。迁出 victim 时，绝不能为了给
    /// victim 腾宿主而把请求自己的 host 前缀 drop 掉——那会让“明明有 KV
    /// Cache”的请求 cold 重算（死在医院门口）。
    pub fn plan_kv_offload_blocks_scoped(
        &mut self,
        chains: &[ChainHash],
        protect: &[ChainHash],
    ) -> StoreResult<crate::leg::BlockOutPlan> {
        match crate::leg::plan_offload_blocks(&mut self.leg, chains) {
            Ok(p) => Ok(p),
            Err(StoreError::Exhausted(_why)) => {
                // 需求 = 本批块数（上界；让位是多删无害的冷块，少删才会再撞）。
                // 本批自身 + 请求保护面都不能被 drop。
                let mut guarded = Vec::with_capacity(chains.len() + protect.len());
                guarded.extend_from_slice(chains);
                guarded.extend_from_slice(protect);
                guarded.sort_unstable();
                guarded.dedup();
                self.relieve_host_slots("plan_kv_offload_blocks_scoped", chains.len(), &guarded)?;
                crate::leg::plan_offload_blocks(&mut self.leg, chains)
            }
            Err(e) => Err(e),
        }
    }
}
