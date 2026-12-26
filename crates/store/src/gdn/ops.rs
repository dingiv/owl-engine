//! `StoreCore` 的状态快照域（GDN 快照 / 行 / 宿主与设备搬运计划）。
//!
//! 纯账与描述：`StateStore` 的语义在这里投影成 engine 可执行的 plan/commit；
//! 没有设备 I/O。

use crate::pool::*;

/// **整体丢弃一条快照资产的结果**。
///
/// store 只出账/给路径，真删文件由 engine 的阻塞池做（盘层零 I/O 纪律）。
/// `disk_path = Some` 时，调用方**必须**在安全点 `unlink`，否则盘上留下死文件。
pub struct SnapAssetDrop {
    /// 丢弃前所在层（设备槽由 engine 清）。
    pub tier: Tier,
    /// 状态账字节。
    #[allow(dead_code)]
    pub bytes: usize,
    /// 盘上副本路径（若该键曾在盘层）。
    pub disk_path: Option<std::path::PathBuf>,
}

/// **快照下沉 begin 阶段回执**：纯计划片 + 已预留的宿主槽台。
///
/// `plan` 与 `begin` 的副作用合并在一次 Store 调用内：调用方拿到的
/// `pieces/table` 已可直接交给设备 swap；失败时 Store 自己完成宿主让位，
/// 不把策略循环留给 engine。
pub struct SnapOffloadBegin {
    /// 设备 → 宿主各平面的搬运片。
    pub pieces: Vec<Vec<owl_iface::contract::SwapPiece>>,
    /// 已借出的宿主槽台（交给设备 swap，成功后带回 `commit_snap_offload`）。
    pub table: SlotTable,
}

/// **快照回灌 begin 阶段回执**：纯计划片 + 已取出的宿主槽台。
pub struct SnapOnloadBegin {
    /// 宿主 → 设备各平面的搬运片。
    pub pieces: Vec<Vec<owl_iface::contract::SwapPiece>>,
    /// 已取出的宿主槽台（交给设备 swap，成功后带回 `commit_snap_onload`）。
    pub table: SlotTable,
}

/// **准入侧丢弃快照的结果**（policy 与账在 store，设备槽清理在 engine）。
pub enum SnapDropOutcome {
    /// 账上已无此键（幂等：调用方只需清理可能残留的设备镜像槽）。
    Missing,
    /// 已出账；`drop` 带原层/字节/盘路径，调用方按层清槽并安排 unlink。
    Dropped {
        /// 丢弃后的资产描述。
        drop: SnapAssetDrop,
        /// 账说设备层但调用方事实为无槽（已强制出账，不再校验清槽）。
        slot_lost: bool,
    },
}

/// **释放一个快照 holder 的结果**（A2）。
///
/// `remaining > 0` ⇒ 只减引用，内容仍在；`dropped = Some` 只在最后一个
/// holder 释放时出现，engine 用它清设备槽/盘文件。
pub struct SnapRelease {
    /// 本次是否实际移除了 holder（false = 本来就没有）。
    pub released: bool,
    /// 释放后剩余 holder 数。
    pub remaining: usize,
    /// 最后一个 holder 释放时的物理丢弃描述。
    pub dropped: Option<SnapAssetDrop>,
}

/// **一次释放 turn 全部快照 pin 的结果**（账在 store，设备槽清理在 engine）。
pub struct TurnSnapRelease {
    /// 释放后产生物理丢弃的 `(key, drop)`（engine 按层清槽/安排 unlink）。
    pub drops: Vec<(SnapKey, SnapAssetDrop)>,
    /// 账上已无此键的幂等项（engine 只需清理可能残留的设备镜像槽）。
    pub missing: Vec<SnapKey>,
}

/// **快照 drop 的两阶段计划**（A5）。
///
/// `plan_drop_snap` 只读检查并返回计划；engine 先校验设备槽，再调用
/// `commit_drop_snap`。计划期间不允许新增 holder（commit 会复核）。
///
/// `forced`（2026-12-04 用户裁决）：**加速面不许拒绝服务** —— 设备槽回灌
/// 挤兑时必须能丢一张旧快照腾位，即便它还挂着 idle 会话的软 holder。
/// forced 计划跳过 `snap_drop_allowed` 与 holder 子集复核；层一致性仍校验
/// （层变了 = 账不平，属真 bug）。
pub struct SnapDropPlan {
    /// 快照键。
    pub key: SnapKey,
    /// 计划时所在层。
    pub tier: Tier,
    /// 状态账字节。
    #[allow(dead_code)]
    pub bytes: usize,
    /// 盘上副本路径（如有）。
    pub disk_path: Option<std::path::PathBuf>,
    /// 计划时的 holder 集合（commit 只允许它收缩，不允许新增）。
    pub holders: std::collections::BTreeSet<crate::gdn::SnapHolder>,
    /// **强制淘汰**（忽略软 holder；硬面由调用方先剔除）。
    pub forced: bool,
}

impl StoreCore {
    // ---------------------------------------------------------------------
    // 状态快照域语义面（快照/行；engine 不直接拿 StateStore）
    // ---------------------------------------------------------------------

    /// **宿主满时可先溢写到磁盘的快照**（只出账；I/O 由 engine 执行）。
    ///
    /// 只选：Host 层、宿主副本在场、盘上尚无副本、淘汰面允许、未被 protect。
    /// 顺序 = **快照专用淘汰序**（Transient → History 均匀/稀疏 → Tail 老边界先 → Fork），
    /// 走 `order_snap_victims`，不借用 KV 的 LRU 排序。
    pub fn snap_host_spill_candidates(
        &self,
        protect: &[SnapKey],
        limit: usize,
    ) -> StoreResult<Vec<SnapKey>> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let cands: Vec<EvictCandidate> = self
            .snapshot
            .state
            .evict_candidates(protect)
            .into_iter()
            .filter(|c| {
                c.tier == Tier::Host
                    && c.snap.is_some_and(|k| {
                        self.snapshot.host.get(k).is_some()
                            && !self.disk.snap_disk_contains(k)
                            && self.snapshot.state.snap_drop_allowed(k)
                    })
            })
            .collect();
        let mut out: Vec<SnapKey> = crate::tier::hooks::order_snap_victims(
            self.gate.evict.as_ref(),
            cands,
            &self.snapshot.state,
        )?
        .into_iter()
        .filter_map(|c| c.snap)
        .collect();
        out.truncate(limit);
        Ok(out)
    }

    /// **宿主满时的统一溢写计划**（store 唯一产地）。
    ///
    /// engine 不再自己挑“先快照还是先 KV”：store 按当前宿主余量算缺口，
    /// 先给快照候选（一条快照可腾多个槽），再给 KV 候选（任意宿主块，
    /// 溢写不丢内容）。engine 只按计划执行 host→disk，并逐项 commit。
    pub fn plan_host_spill(
        &self,
        need: usize,
        protect: &[ChainHash],
    ) -> StoreResult<crate::pool::HostSpillPlan> {
        let free = self.kv_blocks.host_free_slots()?;
        let short = need.saturating_sub(free);
        if short == 0 {
            return Ok(crate::pool::HostSpillPlan::default());
        }
        let snaps = self.snap_host_spill_candidates(&[], short)?;
        let chains = self.kv_blocks.host_spill_candidates(protect, short);
        Ok(crate::pool::HostSpillPlan { snaps, chains })
    }

    /// **三层快照账对账**（运行时；2026-12-03）。
    ///
    /// 盘是内容权威副本：盘上文件在、state 不在 ⇒ 只有 KV 边界仍在时
    /// 才补登记为 Disk；边界已不在 = 孤儿，不能登记成可复用锚点。
    /// state=Host/Disk 但对应层无内容 ⇒ 能回退到另一层就改层，否则出账。
    ///
    /// **配对优先于层修复**：快照身份是 KV 边界；边界不在树/盘时，
    /// Host/Disk 条目整体出账（含宿主副本与盘账），不能再参与 restore。
    /// 设备层孤儿不在这里强删（槽由 engine 清），留待 `check_snapshot_invariants`
    /// 报出，避免 store 单方制造设备槽泄漏。
    ///
    /// 返回 `(补登记, 改层/出账)` 计数；多步失败走完再返回首错。
    /// `drop_unpaired`：**未配对（无 KV 边界）是否直接出账**。
    ///
    /// - boot / idle（`true`）：快照必须与边界 KV 配对，孤儿出账；
    /// - 驱逐收口（`false`）：只做「层内容对账」（Host 无内容 / Disk 无文件），
    ///   不因“边界 KV 恰好不在树上”删掉一张刚沉好的快照 —— 2026-12-04
    ///   引擎回归门抓到：apply_verdict 里无条件出账会把手工/边界的快照清空。
    #[allow(dead_code)] // 测试/内部默认入口；生产经 Store 带在飞保护面调用
    pub fn reconcile_snapshot_layers(
        &mut self,
        drop_unpaired: bool,
    ) -> StoreResult<(usize, usize)> {
        self.reconcile_snapshot_layers_protected(
            drop_unpaired,
            &std::collections::BTreeSet::new(),
        )
    }

    /// 同 [`Self::reconcile_snapshot_layers`]，但跳过 `live` 中的在飞快照
    /// （capture 早于 KV 发布，边界暂不在树里不是孤儿）。
    pub(crate) fn reconcile_snapshot_layers_protected(
        &mut self,
        drop_unpaired: bool,
        live: &std::collections::BTreeSet<SnapKey>,
    ) -> StoreResult<(usize, usize)> {
        let mut repaired = 0usize;
        let mut fixed = 0usize;
        let mut first_err: Option<StoreError> = None;
        let mut note = |r: StoreResult<()>| {
            if first_err.is_none() {
                if let Err(e) = r {
                    first_err = Some(e);
                }
            }
        };

        // 盘上有、state 无：只有边界 KV 在（树或盘）才可补登记。
        if let Some(d) = self.disk.snap.as_ref() {
            let bytes = d.block_bytes();
            let keys: Vec<SnapKey> = d.resident_keys();
            for key in keys {
                if self.snapshot.state.locate(key).is_some() {
                    continue;
                }
                match self.carrier_of(key.boundary()) {
                    Ok(_) => {
                        self.snapshot.state.register_snap(
                            key,
                            bytes,
                            Tier::Disk,
                            SnapDurability::Durable,
                        );
                        repaired += 1;
                    }
                    Err(StoreError::Unknown(_)) => {
                        // 孤儿盘快照：不登记；同时释放盘账，避免永久占预算。
                        // 文件仍在，交给 engine 的 sweep / 下次 boot 处理。
                        note(self.snap_disk_commit_evict(&[key]).map(|_| ()));
                    }
                    Err(e) => note(Err(e)),
                }
            }
        }

        for (key, tier) in self.snapshot.state.snapshot_tiers() {
            let paired = self.carrier_of(key.boundary());
            let unpaired = matches!(paired, Err(StoreError::Unknown(_)));
            if let Err(e) = paired {
                if !unpaired {
                    note(Err(e));
                }
            }
            match tier {
                Tier::Gpu => {
                    // 设备槽的最终释放归 engine；这里只让不变量报告可见。
                }
                Tier::Host => {
                    if unpaired && drop_unpaired && !live.contains(&key) {
                        match self.snapshot.host.evict(key) {
                            Ok(_) | Err(StoreError::Unknown(_)) => {}
                            Err(e) => note(Err(e)),
                        }
                        note(self.snapshot.state.drop_snap_force(key).map(|_| ()));
                        fixed += 1;
                        continue;
                    }
                    if !live.contains(&key) && self.snapshot.host.get(key).is_none() {
                        if self.disk.snap_disk_contains(key) {
                            match self.snapshot.state.set_tier(key, Tier::Disk) {
                                Ok(()) => fixed += 1,
                                Err(e) => note(Err(e)),
                            }
                        } else {
                            match self.snapshot.state.drop_snap_force(key) {
                                Ok(_) => fixed += 1,
                                Err(e) => note(Err(e)),
                            }
                        }
                    }
                }
                Tier::Disk => {
                    if unpaired && drop_unpaired && !live.contains(&key) {
                        // `snap_disk_commit_evict` 在 Disk 是最后副本时
                        // 会同步摘掉状态账；不要在这里再 drop 一次。
                        note(self.snap_disk_commit_evict(&[key]).map(|_| ()));
                        fixed += 1;
                        continue;
                    }
                    if !live.contains(&key) && !self.disk.snap_disk_contains(key) {
                        if self.snapshot.host.get(key).is_some() {
                            match self.snapshot.state.set_tier(key, Tier::Host) {
                                Ok(()) => fixed += 1,
                                Err(e) => note(Err(e)),
                            }
                        } else {
                            match self.snapshot.state.drop_snap_force(key) {
                                Ok(_) => fixed += 1,
                                Err(e) => note(Err(e)),
                            }
                        }
                    }
                }
            }
        }
        match first_err {
            Some(e) => Err(e),
            None => Ok((repaired, fixed)),
        }
    }

    /// **快照 → 对应 KV 边界块载体**（配对查询）。
    ///
    /// `SnapKey` 的身份就是 KV 块边界 `ChainHash`；`None` = 快照不在账，
    /// `Err(Unknown)` = 快照在账但 KV 边界已不在树/盘（孤儿快照）。
#[allow(dead_code)] // low-level test/internal API
    pub fn snap_kv_pair(&self, key: SnapKey) -> StoreResult<Option<crate::pool::SnapKvPair>> {
        let Some(snap_tier) = self.snapshot.state.locate(key) else {
            return Ok(None);
        };
        let kv = self.carrier_of(key.boundary())?;
        Ok(Some(crate::pool::SnapKvPair { snap_tier, kv }))
    }

    /// **孤儿快照清单**（2026-12-20 定谳）：快照在账，但它的 KV 边界已不在树/盘
    /// ⇒ 按成对律**永不可召回**，只会占着设备槽/宿主块把池子逼满（实测一次 boot
    /// 26,490 项、`快照槽挤兑` 224 次）。返回 `(键, 当前层)` 供调用方按层清理。
    ///
    /// 为什么由 store 算而不是各调用方自己判：配对律的定义（`SnapKey` 的身份 =
    /// KV 块边界 `ChainHash`）只在这里，重复实现必然分叉。
    pub fn snap_orphans(&self) -> Vec<(SnapKey, Tier)> {
        self.snapshot
            .state
            .snapshot_tiers()
            .into_iter()
            .filter(|(key, _)| {
                matches!(self.carrier_of(key.boundary()), Err(StoreError::Unknown(_)))
            })
            .collect()
    }

    /// **反向查询：某个 KV 块边界有没有 GDN 快照**。
    ///
    /// 直接由 `SnapKey::at_boundary(chain)` 查 StateStore；返回快照层。
    /// 这是 O(log n) 的精确键查询，不扫全表。
#[allow(dead_code)] // low-level test/internal API
    pub fn snap_for_kv(&self, chain: ChainHash) -> Option<(SnapKey, Tier)> {
        let key = SnapKey::at_boundary(chain);
        self.snapshot.state.locate(key).map(|tier| (key, tier))
    }

    /// **是否是无状态模型**（纯 attention，没有 GDN/线性注意力递推态）。
    ///
    /// 判据 = 状态行字节为 0。此时前缀复用的边界**不需要** GDN 快照：
    /// KV 在页边界上自洽，`reuse_face` 不应再按快照裁剪。
    pub fn state_free(&self) -> bool {
        self.snapshot.state.row_bytes() == 0
    }

    /// 把快照内容放回宿主层（下沉失败回滚/回填）。
    ///
    /// **共享池**：宿主满时先逐本账域最冷快照，再让 KV 块账房宿主副本让位；
    /// 仍装不下 = 响亮拒（调用方按“快照不可落宿主”处理，不静默丢）。
    pub fn snap_host_put(&mut self, key: SnapKey, buf: HostBlock) -> StoreResult<()> {
        if self.snapshot.host.free_slots()? == 0 {
            let need = self.snap_file_bytes().max(1);
            let snap_freed = self.evict_snap_host_bytes(need, &[key])?;
            if self.snapshot.host.free_slots()? == 0 {
                let slots = need.div_ceil(self.kv_blocks.host_slot_bytes().max(1));
                // 边界 KV 与快照同生共死：宿主让位不得反手丢掉这张快照的边界链。
                let protect = self.kv_blocks.chain_blocks(key.boundary());
                let kv_dropped = self.kv_blocks.host_relieve(slots, &protect)?;
                self.kv_blocks.host_drop_free();
                // F6：让位计数被消费；0 让位 = 状态未变，交由下面的 put 裁决（失败即上抛）。
                if kv_dropped == 0 && snap_freed == 0 {
                    owl_shared::log_warn!(
                        "store",
                        "快照回灌宿主：快照与 KV 均无可让位（需 {slots} 槽），交由 put 裁决"
                    );
                }
            }
        }
        self.snapshot.host.put(key, buf)
    }

    /// **按字节逐出状态快照域宿主副本**（共享池让位口；纯账，零 I/O）。
    ///
    /// 出序与 `plan_snap_offload` 同一份（`Transient → History → Tail` + 策略）。
    /// 逐出后 `drop_free()` 把空转缓冲真正还给共享总账；返回释放字节。
    pub(crate) fn evict_snap_host_bytes(
        &mut self,
        need_bytes: usize,
        protect: &[SnapKey],
    ) -> StoreResult<usize> {
        let mut freed = 0usize;
        while freed < need_bytes {
            let cands: Vec<EvictCandidate> = self
                .snapshot
                .state
                .evict_candidates(protect)
                .into_iter()
                .filter(|c| {
                    c.tier == Tier::Host
                        && c.snap
                            .is_some_and(|k| self.snapshot.state.snap_drop_allowed(k))
                })
                .collect();
            if cands.is_empty() {
                break;
            }
            let victim = crate::tier::hooks::order_snap_victims(
                self.gate.evict.as_ref(),
                cands,
                &self.snapshot.state,
            )?
            .into_iter()
            .filter_map(|c| c.snap)
            .next();
            let Some(v) = victim else { break };
            let bytes = self
                .snapshot
                .host
                .get(v)
                .map(|b| b.len())
                .or_else(|| self.snapshot.state.snap_bytes(v))
                .unwrap_or(0);
            self.evict_snap_host_tier(v)?;
            freed = freed.saturating_add(bytes);
        }
        self.snapshot.host.drop_free();
        Ok(freed)
    }

    // ───────────────── 状态快照域搬运口(§25.2;与 KV 块账房同形:store 出计划与账) ─────────────────

    /// 状态快照域的片(逐 (层,quad);`dev_off = 槽 × 行宽`)。
    fn snap_pieces(&self, slot: u32, plane: usize) -> StoreResult<Vec<SwapPiece>> {
        let l = if plane == 0 {
            self.snapshot.layout.as_ref()
        } else {
            self.snapshot.layout_peer.as_ref()
        };
        let layout = l.ok_or_else(|| {
            StoreError::Invariant(format!(
                "状态快照域布局(平面 {plane})未注册(engine 应在 boot 调 attach_snap_layout/…_peer)"
            ))
        })?;
        Ok(layout
            .pieces
            .iter()
            .map(|p| SwapPiece {
                block: p.buf.id,
                dev_off: slot as usize * p.stride_bytes,
                conn_off: 0, // 单条快照的宿主槽 = 连续一条(片内偏移在下面补)
                len: p.stride_bytes,
                slot: ConnSlot(0),
            })
            .collect())
    }

    /// **逐出宿主副本，但保留盘上的权威副本**。
    ///
    /// 磁盘是内容权威层：盘上已有同键时，不能把状态账整体删掉，否则
    /// `snap_host_spill_candidates` 明明看到盘副本、账上却查不到该快照，
    /// holder/role 也一起丢失。这里只降层到 [`Tier::Disk`]；盘上没有副本
    /// 才进行整体 force drop。
    ///
    /// 调用方须先确认 `state=Host` 且 `snap_drop_allowed`；本方法只做
    /// 宿主物理 + 状态层的同刻变更，零 I/O。
    pub(crate) fn evict_snap_host_tier(&mut self, key: SnapKey) -> StoreResult<()> {
        self.snapshot.host.evict(key)?;
        if self.disk.snap_disk_contains(key) {
            self.snapshot.state.set_tier(key, Tier::Disk)?;
        } else {
            let (bytes, holders) = self.snapshot.state.drop_snap_force(key)?;
            if !holders.is_empty() {
                owl_shared::log_debug!(
                    "store",
                    "evict_snap_host_tier: 强制出账快照 {key:?} 丢弃 {} 个 holder（{bytes}B）",
                    holders.len()
                );
            }
        }
        Ok(())
    }

    /// **快照下沉计划**(设备槽 `slot` 上的快照 → 宿主)。
    /// `Busy` = 快照不在账/宿主层已满(零副作用,调用方跳过)。
    ///
    /// **不重要就不搬**(2026-10-19):生成段边界快照逐出即丢 —— 下沉一条
    /// 159 MiB ≈ **50 ms**(实测,页锁定外的 PCIe 速),而生成段每 32 tok 就出
    /// 一条 ⇒ 全下沉 = 每 token 数 MiB 级 PCIe 流量,不可承受。拒语即事实
    /// (调用方回落已有"沉不下⇒丢"路;见 [`SnapDurability`])。
    pub fn plan_snap_offload(
        &self,
        key: SnapKey,
        slot: u32,
    ) -> StoreResult<Vec<Vec<SwapPiece>>> {
        let bytes = self
            .snapshot
            .state
            .snap_bytes(key)
            .ok_or_else(|| StoreError::Unknown(format!("快照 {key:?} 不在账")))?;
        if self.snapshot.state.snap_durability(key) != Some(SnapDurability::Durable) {
            return Err(StoreError::Invariant(format!(
                "快照 {key:?} 不可下沉(生成段边界:链一推进就被取代 ⇒ 逐出即丢)"
            )));
        }
        if bytes != self.snap_file_bytes() {
            return Err(StoreError::Invariant(format!(
                "快照字节不符:账 {bytes} ≠ 布局 {}(单 rank {} × world {})",
                self.snap_file_bytes(),
                self.snapshot.bytes,
                self.world
            )));
        }
        let all = (0..self.world.max(1))
            .map(|plane| {
                let mut pieces = self.snap_pieces(slot, plane)?;
                let mut off = plane * self.snapshot.bytes;
                for p in &mut pieces {
                    p.conn_off = off;
                    off += p.len;
                }
                Ok(pieces)
            })
            .collect::<StoreResult<Vec<_>>>()?;
        Ok(all)
    }

    /// 显式借本次快照下沉的宿主槽台（begin 阶段副作用）。
    pub fn begin_snap_offload(&mut self) -> StoreResult<SlotTable> {
        Ok(SlotTable::one(self.snapshot.host.acquire()?))
    }

    /// **快照下沉前的宿主让位计划（纯查询）**：宿主无空槽，或接近容量且
    /// 无空转块时，按 store 政策选出要逐出/降层的宿主快照；无快照可逐时
    /// 才让 KV 宿主冷面让位。engine 执行 `commit_host_relief` 后重试下沉。
    pub fn plan_snap_host_reclaim(&self, key: SnapKey) -> StoreResult<crate::HostReliefPlan> {
        let host = &self.snapshot.host;
        let free = host.free_slots()?;
        let reuse_floor = host.budget_bytes().saturating_mul(3) / 4;
        let reuse_block = host.free_bytes() == 0 && host.used_bytes() >= reuse_floor;
        if free > 0 && !reuse_block {
            return Ok(crate::HostReliefPlan::default());
        }
        let cands: Vec<crate::policy::EvictCandidate> = self
            .snapshot
            .state
            .evict_candidates(&[key])
            .into_iter()
            .filter(|c| {
                c.tier == Tier::Host
                    && c.snap
                        .is_some_and(|k| self.snapshot.state.snap_drop_allowed(k))
            })
            .collect();
        if !cands.is_empty() {
            let victim = crate::tier::hooks::order_snap_victims(
                self.gate.evict.as_ref(),
                cands,
                &self.snapshot.state,
            )?
            .into_iter()
            .find_map(|c| c.snap);
            if let Some(v) = victim {
                return Ok(crate::HostReliefPlan {
                    kv_chains: Vec::new(),
                    snap_keys: vec![v],
                });
            }
        }
        if free > 0 {
            return Ok(crate::HostReliefPlan::default());
        }
        let need_slots = self
            .snap_file_bytes()
            .div_ceil(self.kv_blocks.host_slot_bytes().max(1));
        let protect = self.kv_blocks.chain_blocks(key.boundary());
        self.plan_host_relief(need_slots, &protect)
    }

    /// **快照下沉记账**(搬运成功后;纯 host):内容落宿主 + 换层。
    pub fn commit_snap_offload(&mut self, key: SnapKey, table: SlotTable) -> StoreResult<()> {
        let buf = table
            .into_slots()
            .into_iter()
            .next()
            .ok_or_else(|| StoreError::Invariant("快照槽台为空".into()))?;
        // **诊断面**(2026-10-28):同键重复落宿主 = 宿主副本留尸(幽灵),
        // 会把 put 变成不变量违反 ⇒ 直接 500。这里先响亮报出世面,再照常拒。
        if self.snapshot.host.get(key).is_some() {
            owl_shared::log_warn!(
                "snap-trace",
                "下沉落宿主撞幽灵 {key:?}:宿主已有该键(状态账={:?},重复落地累计={}) ⇒ 拒落",
                self.snapshot.state.locate(key),
                self.snapshot.host.duplicate_landings()
            );
        }
        self.snapshot.host.put(key, buf)?;
        self.snapshot.state.set_tier(key, Tier::Host)?;
        owl_shared::log_debug!("snap-trace", "offload→Host {key:?}");
        Ok(())
    }

    /// **盘层快照重挂:计划**(`(旧路径, 新路径)`;真 I/O 归 engine 阻塞池)。
    pub(crate) fn plan_rekey_snap_disk(
        &self,
        old: SnapKey,
        new: SnapKey,
    ) -> StoreResult<(std::path::PathBuf, std::path::PathBuf)> {
        if self.snapshot.state.locate(new).is_some() {
            return Err(crate::utils::error::StoreError::Invariant(format!(
                "盘层重挂:{new:?} 已在账"
            )));
        }
        if self.snapshot.state.snap_is_shared(old) {
            return Err(crate::utils::error::StoreError::Busy(format!(
                "盘层重挂:{old:?} 仍被多个 holder 共享"
            )));
        }
        let Some(d) = self.disk.snap.as_ref() else {
            return Err(crate::utils::error::StoreError::Unknown(
                "盘层重挂:未接盘层".into(),
            ));
        };
        d.plan_rekey(old, new)
    }

    /// **盘层快照重挂:落账**(rename 成功后):盘账 + 状态账一起换键。
    pub(crate) fn commit_rekey_snap_disk(&mut self, old: SnapKey, new: SnapKey) -> StoreResult<()> {
        if self.snapshot.state.snap_is_shared(old) {
            return Err(crate::utils::error::StoreError::Busy(format!(
                "盘层重挂落账:{old:?} 仍被多个 holder 共享"
            )));
        }
        let Some(d) = self.disk.snap.as_mut() else {
            return Err(crate::utils::error::StoreError::Unknown(
                "盘层重挂落账:未接盘层".into(),
            ));
        };
        d.commit_rekey(old, new)?;
        if !self.snapshot.state.rekey_snap(old, new) {
            return Err(crate::utils::error::StoreError::Invariant(format!(
                "盘层重挂落账:状态账拒了 {old:?} → {new:?}(账不平)"
            )));
        }
        Ok(())
    }

    /// **快照下沉回滚**(搬运失败):宿主缓冲随失败的 connector 释放,层不动；
    /// begin 借出的 outstanding 计数需显式归还（否则后续预算少一块）。
    pub fn abort_snap_offload(&mut self, _key: SnapKey) {
        self.snapshot.host.cancel_staging(1);
    }

    /// **快照回灌计划**(宿主 → 设备槽 `slot`)。
    pub fn plan_snap_onload(
        &self,
        key: SnapKey,
        slot: u32,
    ) -> StoreResult<Vec<Vec<SwapPiece>>> {
        if self.snapshot.state.locate(key) != Some(Tier::Host)
            || !self.snapshot.host.contains(key)
        {
            return Err(StoreError::Unknown(format!("快照 {key:?} 不在宿主层")));
        }
        let all = (0..self.world.max(1))
            .map(|plane| {
                let mut pieces = self.snap_pieces(slot, plane)?;
                let mut off = plane * self.snapshot.bytes;
                for p in &mut pieces {
                    p.conn_off = off;
                    off += p.len;
                }
                Ok(pieces)
            })
            .collect::<StoreResult<Vec<_>>>()?;
        Ok(all)
    }

    /// 显式取出宿主内容作为回灌槽台（begin 阶段副作用）。
    pub fn begin_snap_onload(&mut self, key: SnapKey) -> StoreResult<SlotTable> {
        Ok(SlotTable::one(self.snapshot.host.take(key)?))
    }

    /// **快照回灌记账**(搬运成功后):缓冲回池 + 层回设备。
    pub fn commit_snap_onload(&mut self, key: SnapKey, table: SlotTable) -> StoreResult<()> {
        self.snapshot.host.recycle_many(table.into_slots());
        self.snapshot.state.set_tier(key, Tier::Gpu)?;
        Ok(())
    }

    /// **快照回灌回滚**(搬运失败):
    /// - 盘上副本仍在 ⇒ 层账退回 `Disk`（盘是权威副本，条目不能删）；
    /// - 盘上没有 ⇒ 内容确实丢了，条目一并删（不留假账；与 KV 块账房
    ///   `abort_offload` 同律）。
    pub fn abort_snap_onload(&mut self, key: SnapKey) -> StoreResult<()> {
        let disk_has = self.disk.snap.as_ref().is_some_and(|d| d.contains(key));
        if disk_has {
            // 盘是权威副本:层账退回 Disk;退不回 = 账失衡,上抛(不许只打日志)
            return self.snapshot.state.set_tier(key, Tier::Disk);
        }
        self.snapshot.state.drop_snap_force(key).map(|_| ())
    }

    /// **整体丢弃一条快照资产**（缓存淘汰 force drop；A2）。
    ///
    /// 与 `drop_snap_host` 的区别:本函数同时清**宿主 + 盘 + 状态账**,
    /// 并返回丢弃前所在层 + 盘路径 —— 设备层的槽由引擎的池清(store 不持
    /// 句柄),盘文件也必须由引擎在阻塞池 unlink(store 零 I/O)。
    ///
    /// **holder 语义**：本函数只服务缓存淘汰/孤儿清理；会 force 移除所有
    /// holder。session 生命周期路径必须用 [`Self::release_snap`]，不能拿
    /// 本函数当“删一个会话引用”。
    pub(crate) fn drop_snap_asset(&mut self, key: SnapKey) -> StoreResult<SnapAssetDrop> {
        let plan = self.plan_drop_snap(key)?;
        self.commit_drop_snap(&plan)
    }

    /// **A5：制定快照 drop 计划（零副作用）**。
    ///
    /// 规则与 A4 一致：无主，或唯一 Session 软 holder 可 Drop；
    /// 共享/Turn pin 返回 `Busy`。设备槽不在这里检查（store 不持设备句柄）。
    /// A5：制定无副作用 drop 计划（尊重 holder 判据）。
    pub(crate) fn plan_drop_snap(&self, key: SnapKey) -> StoreResult<SnapDropPlan> {
        self.plan_drop_snap_impl(key, false)
    }

    /// **强制 drop 计划**：槽位挤兑时丢一张可重算的加速面快照。
    ///
    /// 与 [`Self::plan_drop_snap`] 的唯一差别 = 跳过 `snap_drop_allowed`
    /// （idle 会话的软 holder 不再阻断）。调用方必须先把**硬面**（本次要
    /// 恢复的键、活跃 turn 的 `last_snap`）从候选中剔除 —— store 不猜。
    pub fn plan_drop_snap_forced(&self, key: SnapKey) -> StoreResult<SnapDropPlan> {
        self.plan_drop_snap_impl(key, true)
    }

    fn plan_drop_snap_impl(&self, key: SnapKey, forced: bool) -> StoreResult<SnapDropPlan> {
        let tier = self
            .snapshot
            .state
            .locate(key)
            .ok_or_else(|| crate::utils::error::StoreError::Unknown(format!("快照 {key:?}")))?;
        if !forced && !self.snapshot.state.snap_drop_allowed(key) {
            return Err(crate::utils::error::StoreError::Busy(format!(
                "快照 {key:?} 有共享/Turn holder，不能 drop"
            )));
        }
        let bytes = self
            .snapshot
            .state
            .snap_bytes(key)
            .ok_or_else(|| crate::utils::error::StoreError::Unknown(format!("快照 {key:?}")))?;
        let disk_path = self
            .disk
            .snap
            .as_ref()
            .filter(|d| d.contains(key))
            .and_then(|d| d.path_of(key).map(|p| p.to_path_buf()));
        let holders = self
            .snapshot
            .state
            .snap_holders(key)
            .map(|hs| hs.iter().copied().collect())
            .unwrap_or_default();
        Ok(SnapDropPlan {
            key,
            tier,
            bytes,
            disk_path,
            holders,
            forced,
        })
    }

    /// **A5：提交快照 drop**（物理清理归 store，设备槽归 engine）。
    ///
    /// 复核层/新增 holder；计划后新增 holder = `Busy`，不删状态。
    pub fn commit_drop_snap(&mut self, plan: &SnapDropPlan) -> StoreResult<SnapAssetDrop> {
        let tier = self
            .snapshot
            .state
            .locate(plan.key)
            .ok_or_else(|| crate::utils::error::StoreError::Unknown(format!("快照 {:?}", plan.key)))?;
        if tier != plan.tier {
            return Err(crate::utils::error::StoreError::Invariant(format!(
                "快照 {:?} 层变了:计划 {:?} / 当前 {:?}",
                plan.key, plan.tier, tier
            )));
        }
        if !plan.forced && !self.snapshot.state.snap_drop_allowed(plan.key) {
            return Err(crate::utils::error::StoreError::Busy(format!(
                "快照 {:?} 计划后出现共享/Turn holder",
                plan.key
            )));
        }
        let current: std::collections::BTreeSet<_> = self
            .snapshot
            .state
            .snap_holders(plan.key)
            .map(|hs| hs.iter().copied().collect())
            .unwrap_or_default();
        if !plan.forced && !current.is_subset(&plan.holders) {
            return Err(crate::utils::error::StoreError::Busy(format!(
                "快照 {:?} 计划后新增 holder: 计划 {:?} / 当前 {:?}",
                plan.key, plan.holders, current
            )));
        }
        if self.snapshot.host.get(plan.key).is_some() {
            self.snapshot.host.evict(plan.key)?;
        }
        if let Some(d) = self.disk.snap.as_mut() {
            if d.contains(plan.key) {
                d.commit_evict(&[plan.key]);
            }
        }
        let (bytes, dropped_holders) = self.snapshot.state.drop_snap_force(plan.key)?;
        if !dropped_holders.is_empty() {
            owl_shared::log_debug!(
                "snap-trace",
                "drop-asset {:?} 强制失效 {} 个 holder: {:?}",
                plan.key,
                dropped_holders.len(),
                dropped_holders
            );
        }
        owl_shared::log_debug!(
            "snap-trace",
            "drop-asset {:?} tier={:?} bytes={} disk={}",
            plan.key,
            plan.tier,
            bytes,
            plan.disk_path.is_some()
        );
        Ok(SnapAssetDrop {
            tier: plan.tier,
            bytes,
            disk_path: plan.disk_path.clone(),
        })
    }

    /// **释放一个 holder**（A2 核心）。
    ///
    /// 最后一个 holder 释放时调用 [`Self::drop_snap_asset`] 返回物理丢弃
    /// 描述；仍有别的 holder 时只减引用，内容留在原层。
    pub(crate) fn release_snap(
        &mut self,
        holder: crate::gdn::SnapHolder,
        key: SnapKey,
    ) -> StoreResult<SnapRelease> {
        let (released, remaining) = self.snapshot.state.release_snap_holder(key, holder)?;
        if !released || remaining > 0 {
            return Ok(SnapRelease {
                released,
                remaining,
                dropped: None,
            });
        }
        let dropped = self.drop_snap_asset(key)?;
        Ok(SnapRelease {
            released: true,
            remaining: 0,
            dropped: Some(dropped),
        })
    }

    /// 会话 holder 的释放糖（A1）。
    pub fn release_snap_for_session(
        &mut self,
        session: u64,
        key: SnapKey,
    ) -> StoreResult<SnapRelease> {
        let (removed, remaining) = self
            .snapshot
            .state
            .release_session_snap_holders(key, session)?;
        if removed == 0 || remaining > 0 {
            return Ok(SnapRelease {
                released: removed > 0,
                remaining,
                dropped: None,
            });
        }
        let dropped = self.drop_snap_asset(key)?;
        Ok(SnapRelease {
            released: true,
            remaining: 0,
            dropped: Some(dropped),
        })
    }

    /// **给 turn 加一个硬 pin**（A3）：capture/restore 目标在 turn 内不可被淘汰。
    pub fn pin_snap_for_turn(&mut self, turn: u64, key: SnapKey) -> StoreResult<bool> {
        self.snapshot
            .state
            .add_snap_holder(key, crate::gdn::SnapHolder::Turn(turn))
    }

    /// turn holder 的释放糖。
    pub fn release_snap_for_turn(&mut self, turn: u64, key: SnapKey) -> StoreResult<SnapRelease> {
        self.release_snap(crate::gdn::SnapHolder::Turn(turn), key)
    }

    /// **释放一个 turn 名下全部快照 pin**（唯一生命周期口）。
    ///
    /// `gpu_slot_keys` = 调用方设备池当前真实在槽的快照键（事实输入）；
    /// store 在释放前做 A5 槽/账预检，返回需 engine 处理的丢弃项与幂等缺失项。
    pub fn release_turn_snaps(
        &mut self,
        turn: u64,
        gpu_slot_keys: &[SnapKey],
    ) -> StoreResult<TurnSnapRelease> {
        let keys = self.snapshot.state.turn_snap_keys(turn);
        let mut out = TurnSnapRelease {
            drops: Vec::new(),
            missing: Vec::new(),
        };
        for key in keys {
            if self.snapshot.state.locate(key) == Some(Tier::Gpu)
                && !self
                    .snapshot
                    .state
                    .snap_has_other_holders(key, crate::SnapHolder::Turn(turn))
                && !gpu_slot_keys.contains(&key)
            {
                return Err(crate::StoreError::Invariant(format!(
                    "快照 {key:?} 最后一个 holder 释放前池内无槽(账/槽不平)"
                )));
            }
            match self.release_snap_for_turn(turn, key) {
                Ok(r) => {
                    if let Some(drop) = r.dropped {
                        out.drops.push((key, drop));
                    }
                }
                Err(crate::StoreError::Unknown(_)) => out.missing.push(key),
                Err(e) => return Err(e),
            }
        }
        Ok(out)
    }

    /// **A5：快照三层账对账**（返回不一致项；空 = 干净）。
    #[allow(dead_code)] // 测试/内部默认入口；生产经 Store 带在飞保护面调用
    pub fn check_snapshot_invariants(&self) -> Vec<String> {
        self.check_snapshot_invariants_except(&std::collections::BTreeSet::new())
    }

    /// 同 [`Self::check_snapshot_invariants`]，但 `live` 中的在飞快照跳过
    /// 配对失守报告（边界要等 turn 终局发布）。
    pub(crate) fn check_snapshot_invariants_except(
        &self,
        live: &std::collections::BTreeSet<SnapKey>,
    ) -> Vec<String> {
        let mut out = Vec::new();
        for (key, tier) in self.snapshot.state.snapshot_tiers() {
            match self.carrier_of(key.boundary()) {
                Ok(_) => {}
                Err(StoreError::Unknown(_)) => {
                    if !live.contains(&key) {
                        out.push(format!("快照无 KV 边界（配对失守）: {key:?}"));
                    }
                }
                Err(e) => out.push(format!("快照边界查询失败 {key:?}: {e}")),
            }
            match tier {
                Tier::Gpu => {}
                Tier::Host => {
                    if self.snapshot.host.get(key).is_none() {
                        out.push(format!("state=Host 但宿主无内容: {key:?}"));
                    }
                }
                Tier::Disk => {
                    if self.disk.snap.as_ref().is_none_or(|d| !d.contains(key)) {
                        out.push(format!("state=Disk 但盘上无内容: {key:?}"));
                    }
                }
            }
        }
        for key in self.snapshot.host.resident_blocks() {
            if self.snapshot.state.locate(key) != Some(Tier::Host) {
                out.push(format!(
                    "宿主有内容但 state 非 Host({:?}): {key:?}",
                    self.snapshot.state.locate(key)
                ));
            }
        }
        if let Some(d) = self.disk.snap.as_ref() {
            for key in d.resident_keys() {
                if self.snapshot.state.locate(key).is_none() {
                    out.push(format!("盘上有内容但 state 不在账: {key:?}"));
                }
            }
        }
        out
    }

    /// **状态快照域的出序(判据唯一的一面;§30.6-②)** —— "设备层快照谁该先走"。
    ///
    /// 与 [`Self::plan_need`] 的 `plan_capacity` **共用同一份排序**
    /// (事实档:Transient 先;档内 `EvictPolicy`)。engine 的池只负责
    /// key→槽的物理映射 —— 不再在池里另搞一套 `rank + LRU`。
    ///
    /// `protect` = 点名保住的快照键(绝不入序)。
    pub fn snap_victim_order(&self, protect: &[SnapKey]) -> StoreResult<Vec<SnapKey>> {
        self.snap_victim_order_scoped(protect, &[])
    }

    /// 同 [`Self::snap_victim_order`]；`active_sessions` 仅兼容保留，不用于
    /// 整包硬排除快照（快照由角色/Tail 与 `protect` 保护）。**引擎选快照
    /// 受害者的唯一入口**；顺序/保护都在 store。
    pub(crate) fn snap_victim_order_scoped(
        &self,
        protect: &[SnapKey],
        active_sessions: &[u64],
    ) -> StoreResult<Vec<SnapKey>> {
        let cands: Vec<EvictCandidate> = self
            .snapshot
            .state
            .offload_candidates(protect)
            .into_iter()
            .filter(|c| c.tier == Tier::Gpu)
            .collect();
        Ok(crate::tier::hooks::order_snap_victims_scoped(
            self.gate.evict.as_ref(),
            cands,
            &self.snapshot.state,
            active_sessions,
        )?
        .into_iter()
        .filter_map(|c| c.snap)
        .collect())
    }

    /// **唯一“下一个快照受害者”选择 API**：给定要恢复/捕获的 `key`、点保护键
    /// 与活跃会话事实，按快照专用淘汰策略返回当前受害者。调用方不得自己排序、
    /// 自己兜底 LRU。
#[allow(dead_code)] // low-level test/internal API
    pub fn select_snap_victim(
        &self,
        key: SnapKey,
        protect: &[SnapKey],
        active_sessions: &[u64],
    ) -> StoreResult<Option<SnapKey>> {
        let mut guarded = protect.to_vec();
        if !guarded.contains(&key) {
            guarded.push(key);
        }
        Ok(self
            .snap_victim_order_scoped(&guarded, active_sessions)?
            .into_iter()
            .next())
    }

    /// **注册状态快照域的设备布局**(boot 一次;§25.2):快照 = 一种"块"
    /// (槽 × 片),片 = 每个 (层,quad) 一行宽缓冲。
    pub fn attach_snap_layout(
        &mut self,
        layout: crate::kv::PoolLayout,
    ) -> StoreResult<u64> {
        self.attach_snap_layout_with(layout, 0)
    }

    /// **Layer Split（两段）快照账**：本段布局 + 对端段的额外字节。
    ///
    /// 口径（2026-12-14 M3）：一条快照 = **两段各自切片之和**（PP 无宿主/盘平面 ⇒
    /// `world = 1`）。宿主的块粒度/`snap_file_bytes()`/下沉预算都按这个总数算 ——
    /// 只按首段记会让账**少一半**（与单卡不可比，且宿主层一旦落地就装不下）。
    /// `layout` 仍记本段（主位）那套句柄；两段的**执行**各自用本段的设备槽
    /// （引擎侧 `mirror2` 逐段拍/灌），与这本账无关。
    pub fn attach_snap_layout_staged(
        &mut self,
        layout: crate::kv::PoolLayout,
        peer_slot_bytes: usize,
    ) -> StoreResult<u64> {
        self.attach_snap_layout_with(layout, peer_slot_bytes)
    }

    fn attach_snap_layout_with(
        &mut self,
        layout: crate::kv::PoolLayout,
        extra_bytes: usize,
    ) -> StoreResult<u64> {
        let own = layout.slot_bytes();
        if own == 0 {
            return Err(StoreError::Invariant("状态快照域布局单块字节为 0".into()));
        }
        let bytes = own.saturating_add(extra_bytes);
        if bytes == 0 {
            return Err(StoreError::Invariant("状态快照域布局单条字节为 0".into()));
        }
        // 宿主层的块粒度 = 一条快照 × world 平面(建 host 时未知,故此处重建:预算不变)
        let budget = self.snapshot.host.budget_bytes();
        self.snapshot.host = match self.snapshot.host.shared_budget().cloned() {
            Some(shared) => HostTier::new_shared(bytes.saturating_mul(self.world), shared)?,
            None => HostTier::new(bytes.saturating_mul(self.world), budget)?,
        };
        let epoch = layout.epoch;
        self.snapshot.layout = Some(layout);
        self.snapshot.bytes = bytes;
        self.snapshot.stage_slot_bytes = (extra_bytes > 0).then_some((own, extra_bytes));
        Ok(epoch)
    }

    /// **注册 peer 快照布局**(TP;`world > 1` 必调;两 rank 的快照槽同形)。
    pub fn attach_snap_layout_peer(
        &mut self,
        layout: crate::kv::PoolLayout,
    ) -> StoreResult<u64> {
        let got = layout.slot_bytes();
        if got != self.snapshot.bytes {
            return Err(StoreError::Invariant(format!(
                "peer 快照布局单块字节不符:布局 {got} ≠ 本 rank {}",
                self.snapshot.bytes
            )));
        }
        let epoch = layout.epoch;
        self.snapshot.layout_peer = Some(layout);
        Ok(epoch)
    }

    /// **快照新拍进入设备层的落账口**(单源;引擎在 `capture` 后只调这一个)。
    ///
    /// 为何不能直接 `state.register_snap_owned(.., Tier::Gpu)`:
    /// `SnapKey` 是**块边界内容身份** ⇒ 同一条 token 链重算会得到**同一个键**。
    /// 若该键此前已被下沉到宿主/盘(宿主还留着副本),直接改层账 Gpu 就会
    /// **宿主副本留尸** —— 之后任何 Host 下沉走到 `snap_host.put` 都撞
    /// 「块 … 已在宿主层」⇒ 整个 turn 500(2026-10-28 实测:同 prompt 第 3 次
    /// 必现,truncate 尾部重算时重拍同名边界快照)。
    ///
    /// 判据与 KV 块账房的 `drop_host_chains` 同律:**同身份重绑到设备新槽 ⇒
    /// 旧的宿主/盘副本是幽灵,必须当场丢**。
    ///
    /// 返回 `(幽灵数, 盘上旧路径)`：宿主 + 盘各至多 1；非零 = 上游重算了
    /// 同一身份，属正常事件但要看得见。盘路径由 engine 在安全点 unlink。
    ///
    /// 注意：**不能只出盘账不删文件**——那会让同一路径在下次 capture/spill
    /// 时留下永远不可达的死文件。
    pub fn register_snap_captured(
        &mut self,
        key: SnapKey,
        bytes: usize,
        durability: SnapDurability,
        session: u64,
        depth: usize,
        role: crate::gdn::SnapRole,
    ) -> StoreResult<(usize, Option<std::path::PathBuf>)> {
        let mut ghosts = 0usize;
        if self.snapshot.host.get(key).is_some() {
            self.snapshot.host.evict(key)?;
            ghosts += 1;
        }
        let mut disk_ghost = None;
        if let Some(d) = self.disk.snap.as_mut() {
            if d.contains(key) {
                disk_ghost = d.path_of(key).map(|p| p.to_path_buf());
                d.commit_evict(&[key]);
                ghosts += 1;
            }
        }
        self.snapshot.state.register_snap_owned_role(
            key,
            bytes,
            Tier::Gpu,
            durability,
            session,
            depth,
            role,
        );
        if ghosts > 0 {
            owl_shared::log_debug!(
                "snap-trace",
                "重拍同名边界快照 {key:?} ⇒ 丢掉旧副本 {ghosts} 份(宿主/盘)"
            );
        }
        Ok((ghosts, disk_ghost))
    }

    /// **状态账里某会话最深的持久快照**（边界块号 → token offset）。
    ///
    /// ABA 修复：布局键丢失不等于快照全丢；配对协调器必须看状态账的
    /// History 锚点，否则 B 一进场就会把 A 的 KV + 快照整对删掉。
    pub fn session_persistent_snap_at(&self, session: u64) -> Option<(usize, SnapKey)> {
        let page = self.kv_blocks.block_tokens().max(1);
        self.snapshot
            .state
            .session_persistent_snap_at(session)
            .map(|(depth, key)| (depth.saturating_mul(page), key))
    }

    /// 状态快照域宿主层总槽数(= 预算 / 单条快照字节;0 = 关层)。
    pub(crate) fn snap_host_total_slots(&self) -> usize {
        self.snapshot
            .host
            .budget_bytes()
            .checked_div(self.snap_file_bytes().max(1))
            .unwrap_or(0)
    }

    ///
    /// **一条快照的总字节 = `snap_bytes × world`**(2026-11-01 P1 收尾)。
    ///
    /// 三处口径必须一致,TP 下差一个 `world` 就会"账 159 MB ≠ 布局 79 MB":
    /// - 盘上一个文件(内容账域)= 全平面;
    /// - 宿主层一块(`attach_snap_layout` 按 `bytes × world` 建);
    /// - `StateStore` 记的 `snap_bytes(key)` = 全平面。 单 rank 的 `snap_bytes` 只用于**平面内**偏移(swap piece 的 stride)。
    pub fn snap_file_bytes(&self) -> usize {
        self.snapshot.bytes.saturating_mul(self.world)
    }
}


impl StoreCore {
    /// **快照布局规划器配置注入**（boot 由 `Store` 调一次）。
    pub fn set_snap_plan_cfg(&mut self, cfg: crate::gdn::plan::SnapPlanCfg) {
        self.snap_plan = cfg;
    }

    /// 当前布局规划器配置（报告/诊断）。
    pub fn snap_plan_cfg(&self) -> crate::gdn::plan::SnapPlanCfg {
        self.snap_plan
    }
}

impl Store {
    /// **快照只读视图**：一次返回 tier/durability/holder/层在场事实。
    pub fn snapshot_view(&self, key: crate::SnapKey) -> crate::gdn::SnapshotView {
        let state = &self.core.snapshot.state;
        let (session, depth) = state.snap_session(key).unwrap_or((0, 0));
        crate::gdn::SnapshotView {
            tier: state.locate(key),
            durability: state.snap_durability(key),
            holder_count: state.snap_holder_count(key).unwrap_or(0),
            has_any_turn_holder: state.snap_has_any_turn_holder(key),
            host_present: self.core.snapshot.host.contains(key),
            disk_present: self.core.disk.snap_disk_contains(key),
            session,
            depth,
            bytes: state.snap_bytes(key).unwrap_or(0),
        }
    }

    /// 快照当前层账（None = 不在账）。
    pub(crate) fn snap_locate(&self, key: crate::SnapKey) -> Option<crate::Tier> {
        self.core.snapshot.state.locate(key)
    }

    /// 快照是否还有其他 holder（crate 内部；engine 用下面两个语义口）。
    pub(crate) fn snap_has_other_holders(
        &self,
        key: crate::SnapKey,
        holder: crate::SnapHolder,
    ) -> bool {
        self.core.snapshot.state.snap_has_other_holders(key, holder)
    }

    /// 除该 turn 外，是否还有其他 holder。
    pub fn snap_has_other_turn_holders(&self, key: crate::SnapKey, turn: u64) -> bool {
        self.snap_has_other_holders(key, crate::SnapHolder::Turn(turn))
    }

    /// 除该会话外，是否还有其他 holder。
    pub fn snap_has_other_session_holders(&self, key: crate::SnapKey, session: u64) -> bool {
        self.snap_has_other_holders(key, crate::SnapHolder::Session(session))
    }

    /// **释放 turn 名下全部快照 holder**（A5 槽/账预检 + 幂等未知收口一次完成）。
    pub fn release_turn_snaps(
        &mut self,
        turn: u64,
        gpu_slot_keys: &[crate::SnapKey],
    ) -> crate::StoreResult<crate::TurnSnapRelease> {
        self.core.release_turn_snaps(turn, gpu_slot_keys)
    }

    /// 全部快照的层账列表。
    pub fn snapshot_tiers(&self) -> Vec<(crate::SnapKey, crate::Tier)> {
        self.core.snapshot.state.snapshot_tiers()
    }

    /// 快照孤儿（内容与层账不一致的条目；在飞 turn 的未发布边界不算孤儿）。
    pub fn snap_orphans(
        &self,
        active: &[crate::ActiveTurnAssetFacts<'_>],
    ) -> Vec<(crate::SnapKey, crate::Tier)> {
        let live = self.live_turn_snap_keys(active);
        self.core
            .snap_orphans()
            .into_iter()
            .filter(|(key, _)| !live.contains(key))
            .collect()
    }

    /// 快照三层账不变量检查（空 = 干净；跳过在飞 turn 未发布的边界配对）。
    pub fn check_snapshot_invariants(
        &self,
        active: &[crate::ActiveTurnAssetFacts<'_>],
    ) -> Vec<String> {
        let live = self.live_turn_snap_keys(active);
        self.core.check_snapshot_invariants_except(&live)
    }

    /// 给 turn 加快照 holder。
    pub fn pin_snap_for_turn(
        &mut self,
        turn: u64,
        key: crate::SnapKey,
    ) -> crate::StoreResult<bool> {
        self.core.pin_snap_for_turn(turn, key)
    }

    /// 释放 turn 的快照 holder。
    pub fn release_snap_for_turn(
        &mut self,
        turn: u64,
        key: crate::SnapKey,
    ) -> crate::StoreResult<crate::SnapRelease> {
        self.core.release_snap_for_turn(turn, key)
    }

    /// 释放 session 的快照 holder。
    pub fn release_snap_for_session(
        &mut self,
        session: u64,
        key: crate::SnapKey,
    ) -> crate::StoreResult<crate::SnapRelease> {
        self.core.release_snap_for_session(session, key)
    }

    /// **快照丢弃（准入/替换用）**：计划、设备槽事实校验与强制重试一次收口。
    ///
    /// 调用方只报设备槽是否在场；是否因槽丢失而强制出账由 store 决定。
    /// `Ok(Missing)` = 账上已无此键（幂等）；`Ok(Dropped)` = 已出账。
    pub fn drop_snap_asset_for_admit(
        &mut self,
        key: crate::SnapKey,
        force: bool,
        dev_slot_present: bool,
    ) -> crate::StoreResult<crate::SnapDropOutcome> {
        let planned = if force {
            self.core.plan_drop_snap_forced(key)
        } else {
            self.core.plan_drop_snap(key)
        };
        let plan = match planned {
            Ok(p) => p,
            Err(crate::StoreError::Unknown(_)) => return Ok(crate::SnapDropOutcome::Missing),
            Err(e) => return Err(e),
        };
        if plan.tier == crate::Tier::Gpu && !dev_slot_present {
            let forced = match self.core.plan_drop_snap_forced(key) {
                Ok(p) => p,
                Err(crate::StoreError::Unknown(_)) => {
                    return Ok(crate::SnapDropOutcome::Missing);
                }
                Err(e) => return Err(e),
            };
            let drop = self.core.commit_drop_snap(&forced)?;
            return Ok(crate::SnapDropOutcome::Dropped {
                drop,
                slot_lost: true,
            });
        }
        let drop = self.core.commit_drop_snap(&plan)?;
        Ok(crate::SnapDropOutcome::Dropped {
            drop,
            slot_lost: false,
        })
    }

    /// 宿主可下沉的快照候选（按 store 策略排序）。
    pub fn snap_host_spill_candidates(
        &self,
        protect: &[crate::SnapKey],
        limit: usize,
    ) -> crate::StoreResult<Vec<crate::SnapKey>> {
        self.core.snap_host_spill_candidates(protect, limit)
    }

    /// 宿主层累计逐出字节。
    pub fn snap_host_evicted_bytes(&self) -> u64 {
        self.core.snapshot.host.evicted_bytes()
    }

    /// 宿主层 hint 失败次数。
    pub fn snap_host_hint_failures(&self) -> usize {
        self.core.snapshot.host.hint_failures()
    }

    /// 快照密度/锚点规划配置。
    pub fn snap_plan_cfg(&self) -> crate::SnapPlanCfg {
        self.core.snap_plan_cfg()
    }

}

impl Store {
    /// 登记一张快照（测试/诊断直入口）。
    pub fn register_snap(
        &mut self,
        key: crate::SnapKey,
        bytes: usize,
        tier: crate::Tier,
        durability: crate::SnapDurability,
    ) {
        self.core
            .snapshot
            .state
            .register_snap(key, bytes, tier, durability);
    }

    /// 快照状态账统计。
    pub fn snap_stats(&self) -> crate::gdn::StateStats {
        self.core.snapshot.state.stats()
    }

    /// 快照淘汰候选（按保护面过滤）。
    pub fn snap_evict_candidates(&self, protect: &[crate::SnapKey]) -> Vec<crate::EvictCandidate> {
        self.core.snapshot.state.evict_candidates(protect)
    }

    /// 放快照内容进宿主层。
    pub fn snap_host_put(
        &mut self,
        key: crate::SnapKey,
        buf: crate::HostBlock,
    ) -> crate::StoreResult<()> {
        self.core.snap_host_put(key, buf)
    }

    /// 快照宿主层已用字节。
    pub fn snap_host_used_bytes(&self) -> usize {
        self.core.snapshot.host.used_bytes()
    }

    /// GDN 单行字节。
    pub fn snap_state_row_bytes(&self) -> usize {
        self.core.snapshot.state.row_bytes()
    }

    /// 借一行给指定 owner（测试/系统面）。
    pub fn borrow_row_owner(&mut self, owner: crate::Owner) -> crate::StoreResult<usize> {
        self.core.snapshot.state.borrow_row(owner)
    }

    /// 按 token 命中查询（无 tags 版本）。
    pub fn match_prefix(
        &mut self,
        tokens: &[u32],
    ) -> crate::StoreResult<(crate::ChainHit, crate::RecallHit)> {
        self.core.match_prefix(tokens)
    }

    /// 计算 tokens 的链尾内容身份。
    pub fn tail_hash(&self, tokens: &[u32], full_blocks: usize) -> Option<crate::ChainHash> {
        self.core.kv_blocks.tail_hash(tokens, full_blocks)
    }

    /// 块在链上的深度。
    pub fn depth_of(&self, chain: crate::ChainHash) -> usize {
        self.core.kv_blocks.depth_of(chain)
    }

    /// 快照盘层路径。
    pub fn snap_disk_path_of(&self, key: crate::SnapKey) -> Option<&std::path::Path> {
        self.core.disk.snap_disk_path_of(key)
    }

    /// KV 盘层空闲槽。
    pub fn kv_disk_free_slots(&self) -> crate::StoreResult<usize> {
        self.core.disk.kv_disk_free_slots()
    }

    /// 快照盘层空闲槽。
    pub fn snap_disk_free_slots(&self) -> crate::StoreResult<usize> {
        self.core.snap_disk_free_slots()
    }

    /// 快照盘层驻留条数。
    pub(crate) fn snap_disk_resident_count(&self) -> usize {
        self.core.disk.snap_disk_resident_count()
    }

    /// **外部选择层索引字节事实**（engine 上报；Store 只入容量账/报告）。
    pub fn report_index_bytes(&mut self, bytes: usize) -> crate::StoreResult<()> {
        self.core.report_index_bytes(bytes)
    }
}
