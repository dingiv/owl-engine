//! `StoreCore` 的 KV 块账房（块身份 / 前缀命中 / 宿主与设备搬运计划）。
//!
//! 只做 store 侧账与描述；真正的 swap/drop 在 engine。

use crate::pool::*;

/// 载体 → 层（设备槽 = GPU，宿主 = Host，盘 = Disk）。
fn tier_of_carrier(c: Carrier) -> Tier {
    match c {
        Carrier::Device(_) => Tier::Gpu,
        Carrier::Host => Tier::Host,
        Carrier::Disk => Tier::Disk,
    }
}

#[allow(dead_code)] // 低层/测试内部 API：公开面收窄后仅内部或诊断路径使用
impl StoreCore {
    // ---------------------------------------------------------------------
    // KV 块账房跨域语义面（纯块账方法直接在 kv_blocks 子域暴露）
    // ---------------------------------------------------------------------

    /// 查询块当前载体（合并宿主/磁盘口径后的对外结果）；不在账则报错。
    pub fn carrier_of(&self, chain: ChainHash) -> StoreResult<Carrier> {
        let c = self.kv_blocks.carrier_of(chain)?;
        if matches!(c, Carrier::Host)
            && !self.kv_blocks.host_contains(chain)
            && self.disk.kv_disk_contains(chain)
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
    ) -> StoreResult<crate::pool::SwapKvPlan> {
        let n = out.len().min(incoming.len());
        let mut plan = crate::pool::SwapKvPlan::default();
        if n == 0 {
            return Ok(plan);
        }
        for h in out.iter().take(n) {
            let Carrier::Device(slot) = self.carrier_of(*h)? else {
                return Err(StoreError::Busy(format!("swap 换出块 {h:?} 不在设备层")));
            };
            if self.kv_blocks.slot_refs(slot) != 1 {
                return Err(StoreError::Busy(format!(
                    "swap 换出块 {h:?}(槽 {slot})仍被 {} 个持有者引用",
                    self.kv_blocks.slot_refs(slot)
                )));
            }
            plan.out.push((*h, slot));
        }
        for (h, (_, slot)) in incoming.iter().take(n).zip(plan.out.iter()) {
            if matches!(self.carrier_of(*h), Ok(Carrier::Device(_))) {
                return Err(StoreError::Busy(format!("swap 换入块 {h:?} 仍有设备绑定")));
            }
            if !self.kv_blocks.host_contains(*h) {
                return Err(StoreError::Busy(format!("swap 换入块 {h:?} 不在宿主层")));
            }
            plan.incoming.push((*h, *slot));
        }
        plan.out_pieces = (0..self.kv_blocks.planes())
            .map(|p| crate::kv::out_pieces(&self.kv_blocks, &plan.out, p))
            .collect::<StoreResult<Vec<_>>>()?;
        plan.in_pieces = (0..self.kv_blocks.planes())
            .map(|p| crate::kv::in_pieces(&self.kv_blocks, &plan.incoming, 0, p))
            .collect::<StoreResult<Vec<_>>>()?;
        Ok(plan)
    }

    /// **快照布局**（纯函数；规则与容量由调用方从账本取好后喂入）。
    pub(crate) fn plan_snap_layout(
        &self,
        input: &crate::gdn::plan::SnapPlanInput<'_>,
    ) -> crate::gdn::plan::SnapPlan {
        crate::gdn::plan::plan(&self.snap_plan, input)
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
            blocks: kv_tier.map_or(0, |_| self.kv_blocks.chain_len(id.chain)),
        };
        self.kv_blocks.note_probe(hit.kv_tier.is_some());
        self.snapshot.state.note_probe(hit.snap_tier.is_some());
        Ok(hit)
    }

    /// 块在 KV 块账房的层（F8）：`Unknown`（不在账里）= `None`，这是查询的合法答案；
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
            let present = hit.slots[idx].is_some()
                || self.kv_blocks.host_contains(h)
                || self.disk.kv_disk_contains(h);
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
            Some(Tier::Host) => self.snapshot.host.contains(key),
            Some(Tier::Disk) => self.disk.snap_disk_contains(key),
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
        let m = self.kv_blocks.match_prefix_tagged(tokens, tags)?;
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

    /// **纯查询命中**（不 touch/不记 hit-miss）：plan_* / protect 路径用。
    pub fn lookup_prefix_tagged(
        &self,
        tokens: &[u32],
        tags: &[crate::kv::BlockTag],
    ) -> StoreResult<(ChainHit, RecallHit)> {
        let m = self.kv_blocks.lookup_prefix_tagged(tokens, tags)?;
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

    /// **块表增长 = 消费本 turn 的 ActiveFloor Grant**（engine 只报 turn 事实，
    /// 不再感知 ReservationId）。
    pub(crate) fn ensure_for_turn_len(
        &mut self,
        turn: u64,
        table: &mut Vec<u32>,
        target_len: usize,
    ) -> StoreResult<()> {
        let grant = self
            .gate
            .reservations
            .find_turn_grant(turn, ReservationKind::ActiveFloor)
            .ok_or_else(|| StoreError::Unknown(format!(
                "ensure_for_len: turn {turn} 无 ActiveFloor Grant"
            )))?;
        self.ensure_for_len(grant, table, target_len)
    }

    /// **块表增长 = 消费 grant**(P0-4)。无 grant / 额度不足 = 结构化预算错,
    /// 不再靠“池里刚好有空槽”静默放行。
    pub fn ensure_for_len(
        &mut self,
        grant: ReservationId,
        table: &mut Vec<u32>,
        target_len: usize,
    ) -> StoreResult<()> {
        let page = self.kv_blocks.block_tokens().max(1);
        let need = target_len.div_ceil(page);
        let delta = need.saturating_sub(table.len());
        owl_shared::log_debug!(
            "kv-move",
            "core-ensure target={target_len} page={page} need={need} table={} delta={delta} free={}",
            table.len(),
            self.kv_blocks.slots_free()
        );
        if delta == 0 {
            return Ok(());
        }
        let bytes = delta
            .checked_mul(self.kv_blocks.slot_bytes())
            .ok_or_else(|| StoreError::Budget("ensure_for_len: 字节溢出".into()))?;
        self.gate.reservations.consume(grant, delta, bytes)?;
        match self.kv_blocks.ensure_for_len(table, target_len) {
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
        self.kv_blocks.host_drop_free();
        let mut free = self.kv_blocks.host_free_slots()?;
        if free < slots {
            let short = slots - free;
            let dropped = self.kv_blocks.host_relieve(short, protect)?;
            if dropped > 0 {
                owl_shared::log_info!(
                    "store",
                    "宿主批量预占:逐最冷 {dropped} 块（需 {slots} 槽，保护本批 {} 条链）",
                    protect.len()
                );
            }
            self.kv_blocks.host_drop_free();
            free = self.kv_blocks.host_free_slots()?;
        }
        if free < slots {
            let before = free;
            let need_bytes = (slots - free).saturating_mul(self.kv_blocks.host_slot_bytes());
            let freed = self.evict_snap_host_bytes(need_bytes, &[])?;
            free = self.kv_blocks.host_free_slots()?;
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
    pub fn host_fill(&mut self, chain: ChainHash, buf: crate::tier::host::HostBlock) -> StoreResult<()> {
        if self.kv_blocks.host_enabled() && self.kv_blocks.host_free_slots()? == 0 {
            let protect = self.kv_blocks.chain_blocks(chain);
            self.relieve_host_slots("host_fill", 1, &protect)?;
        }
        self.kv_blocks.host_put(chain, buf)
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
        let mut kv_dropped = 0usize;
        let mut snap_freed = 0usize;
        for _ in 0..8 {
            if self.kv_blocks.host_free_slots()? >= need {
                break;
            }
            let plan = self.plan_host_relief(need, protect)?;
            if plan.is_empty() {
                break;
            }
            let (kv, snap) = self.commit_host_relief(&plan)?;
            kv_dropped += kv;
            snap_freed += snap;
            if kv == 0 && snap == 0 {
                break;
            }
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
    pub fn plan_kv_offload(&self, tail: ChainHash) -> StoreResult<crate::kv::OutPlan> {
        // 纯计划：宿主满 = Exhausted，由 engine 先问 `plan_host_relief` 并
        // `commit_host_relief` 再重试；本函数不改任何宿主账。
        crate::kv::plan_offload(&self.kv_blocks, tail)
    }

    /// 显式借整链下沉宿主槽台（begin 阶段副作用）。
    pub fn begin_kv_offload(
        &mut self,
        plan: &mut crate::kv::OutPlan,
    ) -> StoreResult<()> {
        crate::kv::begin_offload(&mut self.kv_blocks, plan)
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
        &self,
        chains: &[ChainHash],
    ) -> StoreResult<crate::kv::BlockOutPlan> {
        self.plan_kv_offload_blocks_scoped(chains, &[])
    }

    /// 显式借逐块下沉宿主槽台（begin 阶段副作用）。
    pub fn begin_kv_offload_blocks(
        &mut self,
        plan: &mut crate::kv::BlockOutPlan,
    ) -> StoreResult<()> {
        crate::kv::begin_offload_blocks(&mut self.kv_blocks, plan)
    }

    /// **带保护面的逐块下沉计划**：宿主满时让位只能动 `protect` 之外的块。
    ///
    /// `protect` = 当前请求实际要回灌的链。迁出 victim 时，绝不能为了给
    /// victim 腾宿主而把请求自己的 host 前缀 drop 掉——那会让“明明有 KV
    /// Cache”的请求 cold 重算（死在医院门口）。
    pub(crate) fn plan_kv_offload_blocks_scoped(
        &self,
        chains: &[ChainHash],
        _protect: &[ChainHash],
    ) -> StoreResult<crate::kv::BlockOutPlan> {
        // 纯计划：宿主满 = Exhausted，由 engine 调 `plan_host_relief` +
        // `commit_host_relief` 再重试（保护面仍由调用方带进 relief 计划）。
        crate::kv::plan_offload_blocks(&self.kv_blocks, chains)
    }

    /// **宿主让位计划（纯查询）**：宿主空闲槽不足 `need` 时，先按冷序列
    /// 要丢的宿主 KV 块，仍缺则按快照出序列要逐出/降层的宿主快照。
    /// plan 自身不改账；engine 执行 `commit_host_relief` 后才落账。
    pub(crate) fn plan_host_relief(
        &self,
        need: usize,
        protect: &[ChainHash],
    ) -> StoreResult<crate::HostReliefPlan> {
        let free = self.kv_blocks.host_free_slots()?;
        let short = need.saturating_sub(free);
        if short == 0 {
            return Ok(crate::HostReliefPlan::default());
        }
        let kv_chains = self.kv_blocks.host_prune_candidates(protect, short);
        let remain = short.saturating_sub(kv_chains.len());
        let mut snap_keys = Vec::new();
        if remain > 0 {
            let need_bytes = remain.saturating_mul(self.kv_blocks.host_slot_bytes());
            let cands: Vec<crate::policy::EvictCandidate> = self
                .snapshot
                .state
                .evict_candidates(&[])
                .into_iter()
                .filter(|c| {
                    c.tier == Tier::Host
                        && c.snap
                            .is_some_and(|k| self.snapshot.state.snap_drop_allowed(k))
                })
                .collect();
            let ordered = crate::tier::hooks::order_snap_victims(
                self.gate.evict.as_ref(),
                cands,
                &self.snapshot.state,
            )?;
            let mut freed = 0usize;
            for cand in ordered {
                let Some(key) = cand.snap else { continue };
                let bytes = self
                    .snapshot
                    .host
                    .get(key)
                    .map(|b| b.len())
                    .or_else(|| self.snapshot.state.snap_bytes(key))
                    .unwrap_or(0);
                snap_keys.push(key);
                freed = freed.saturating_add(bytes);
                if freed >= need_bytes {
                    break;
                }
            }
        }
        Ok(crate::HostReliefPlan {
            kv_chains,
            snap_keys,
        })
    }

    /// **提交宿主让位计划**：false/unknown 幂等跳过；返回实际
    /// `(KV 块数, 快照字节)`。调用方据实际释放量决定是否重 plan。
    pub fn commit_host_relief(
        &mut self,
        plan: &crate::HostReliefPlan,
    ) -> StoreResult<(usize, usize)> {
        self.kv_blocks.host_drop_free();
        let mut kv_dropped = 0usize;
        for chain in &plan.kv_chains {
            match self.kv_blocks.drop_cached(*chain) {
                Ok(()) => kv_dropped += 1,
                Err(StoreError::Busy(_)) => {}
                Err(StoreError::Unknown(_)) => {
                    owl_shared::metrics::with_metrics_store(|m| {
                        m.counter_add("store.host.relieve_unknown", 1, file!(), line!());
                    });
                }
                Err(e) => return Err(e),
            }
        }
        self.kv_blocks.record_host_relief(kv_dropped);
        self.kv_blocks.host_drop_free();
        let mut snap_freed = 0usize;
        for key in &plan.snap_keys {
            let bytes = self
                .snapshot
                .host
                .get(*key)
                .map(|b| b.len())
                .or_else(|| self.snapshot.state.snap_bytes(*key))
                .unwrap_or(0);
            if self.snapshot.state.locate(*key) != Some(Tier::Host) {
                continue;
            }
            self.evict_snap_host_tier(*key)?;
            snap_freed = snap_freed.saturating_add(bytes);
        }
        self.kv_blocks.host_drop_free();
        Ok((kv_dropped, snap_freed))
    }
}

impl Store {
    /// 宿主层 KV 空闲槽数。
    pub(crate) fn host_free_slots(&self) -> crate::StoreResult<usize> {
        self.core.kv_blocks.host_free_slots()
    }

    /// 宿主满时的溢写计划（快照先、KV 后）。
    pub fn plan_host_spill(
        &self,
        need: usize,
        protect: &[crate::ChainHash],
    ) -> crate::StoreResult<crate::pool::HostSpillPlan> {
        self.core.plan_host_spill(need, protect)
    }

    /// 取宿主块内容（用于 swap/回灌）。
    pub fn host_take(&mut self, hash: crate::ChainHash) -> crate::StoreResult<crate::HostBlock> {
        self.core.kv_blocks.host_take(hash)
    }

    /// 放回宿主块内容（失败回滚/回填）。
    pub fn host_put(
        &mut self,
        hash: crate::ChainHash,
        buf: crate::HostBlock,
    ) -> crate::StoreResult<()> {
        self.core.kv_blocks.host_put(hash, buf)
    }

    /// swap 落账。
    pub fn commit_swap(
        &mut self,
        out: &[(crate::ChainHash, u32)],
        incoming: &[crate::ChainHash],
        out_host: crate::SlotTable,
        in_host: crate::SlotTable,
    ) -> crate::StoreResult<()> {
        self.core
            .kv_blocks
            .commit_swap(out, incoming, out_host, in_host)
    }

    /// 链尾设备驻留块（从叶往根，最多 max_blocks）。
    pub fn tail_device_blocks(
        &self,
        tail: crate::ChainHash,
        max_blocks: usize,
    ) -> Vec<crate::ChainHash> {
        self.core.kv_blocks.tail_device_blocks(tail, max_blocks)
    }

    /// 链上全部块身份（root → tail）。
    pub fn chain_blocks(&self, tail: crate::ChainHash) -> Vec<crate::ChainHash> {
        self.core.kv_blocks.chain_blocks(tail)
    }

    /// 整会话分支塌缩（保留前缀）。
    pub fn prune_session_to_depth(
        &mut self,
        session: u64,
        keep_blocks: usize,
        max_blocks: usize,
    ) -> crate::StoreResult<usize> {
        self.core
            .kv_blocks
            .prune_session_to_depth(session, keep_blocks, max_blocks)
    }

    /// 整会话分支塌缩（不保留前缀）。
    pub fn prune_session(&mut self, session: u64, max_blocks: usize) -> crate::StoreResult<usize> {
        self.core.kv_blocks.prune_session(session, max_blocks)
    }

    /// 单链尾删。
    pub fn prune_branch(
        &mut self,
        tail: crate::ChainHash,
        max_blocks: usize,
    ) -> crate::StoreResult<usize> {
        self.core.kv_blocks.prune_branch(tail, max_blocks)
    }

    /// 宿主让位计数。
    pub fn host_relief_blocks(&self) -> u64 {
        self.core.kv_blocks.host_relief_blocks()
    }

    /// 离树盘孤儿结算。
    pub fn settle_disk_orphans(&mut self) -> crate::StoreResult<usize> {
        self.core.settle_disk_orphans()
    }

    /// 取出待删盘文件路径。
    pub fn take_disk_unlinks(&mut self) -> Vec<std::path::PathBuf> {
        self.core.disk.take_unlinks()
    }
}

impl Store {
    /// 召回信号（attention-aware 驱逐策略的 keep-score 输入）。
    pub fn note_recall(&self, selected: &[crate::ChainHash]) -> crate::StoreResult<()> {
        self.core.gate.note_recall(selected)
    }

    /// 前缀复用成功后的链 LRU 触达（存储资产账操作）。
    pub fn touch_chains(&mut self, hashes: &[crate::ChainHash]) {
        self.core.kv_blocks.touch_chains(hashes);
    }
}
