//! **快照域**：设备/宿主/盘层快照的 offload、onload、替换与预热。
//!
//! 方法以 `impl Memory` 分散在子模块；状态仍由父模块的 `Memory` 独占。

#![allow(clippy::needless_range_loop)] // 页/维度序循环：下标同时是坐标，zip 会藏住对应关系
use super::*;
use crate::scheduler::SnapDiskOp;

impl Memory {
    /// **盘上快照超预算回收**（Idle 拍；2026-11-24）。
    ///
    /// 正常写盘由 `spill_snap` 保证不超预算；但历史 bug/启动 `adopt`
    /// 可能把 `used > budget` 带进来（adopt 故意不按预算裁，避免砍掉链根）。
    /// 这里按盘层 LRU 逐到预算内，文件和状态账一起出账。
    pub(crate) async fn enforce_snap_disk_budget(&mut self) -> Result<()> {
        let (used, budget) = (
            self.bank.snap_disk_used_bytes(),
            self.bank.snap_disk_budget_bytes(),
        );
        if used <= budget {
            return Ok(());
        }
        let over = used.saturating_sub(budget);
        let evp = self.bank.snap_disk_plan_evict_sessions(over, &[], &[]);
        if evp.victims.is_empty() {
            owl_shared::log_warn!(
                "store",
                "盘账超预算 {:.1} MiB 但 LRU 无可逐条目",
                over as f64 / 1048576.0
            );
            return Ok(());
        }
        let paths: Vec<std::path::PathBuf> = evp.victims.iter().map(|(_, p)| p.clone()).collect();
        let keys: Vec<owl_store::SnapKey> = evp.victims.iter().map(|(k, _)| *k).collect();
        let n = crate::disk_io::remove_files(paths).await;
        let freed = self.bank.snap_disk_commit_evict(&keys)?;
        owl_shared::log_warn!(
            "store",
            "盘账超预算 {:.1} MiB ⇒ LRU 回收 {} 条 / {} 文件 / 出账 {:.1} MiB",
            over as f64 / 1048576.0,
            keys.len(),
            n,
            freed as f64 / 1048576.0
        );
        Ok(())
    }

    /// **盘上快照死文件清点**(Idle 拍;2026-11-24)。
    ///
    /// store 的账只能保证"账上条目有路径"；历史 bug/崩溃可能留下**不在
    /// 盘账里**的 `.bin`。这些文件对引擎永远不可达，却会占满 `disk_dir`。
    /// 这里只扫**快照根**：`keep` = 盘账当前所有活路径，其余 `.bin` 删除。
    /// 不碰 KV 根（KV 有索引重建/链根语义，不能按"不在账"贸然删）。
    pub(crate) async fn sweep_snap_disk_orphans(&mut self) -> Result<()> {
        let (root, keep) = {
            if !self.bank.snap_disk_enabled() {
                return Ok(());
            }
            let Some(root) = self.bank.snap_disk_root().map(|p| p.to_path_buf()) else {
                return Ok(());
            };
            (root, self.bank.snap_disk_live_paths())
        };
        let state_snaps = self.bank.state_stats().snaps;
        if keep.is_empty() && state_snaps > 0 {
            owl_shared::log_warn!(
                "store",
                "盘死文件清点跳过:盘账为空但状态账仍有 {state_snaps} 条 —— 不删未知文件（先查账/盘对账）"
            );
            return Ok(());
        }
        let rep =
            tokio::task::spawn_blocking(move || crate::disk_io::sweep_unaccounted(&root, &keep))
                .await
                .map_err(|e| ModelError::Msg(format!("盘死文件清点任务 join 失败:{e}")))?;
        if rep.removed > 0 {
            owl_shared::metrics::with_metrics_store(|m| {
                m.counter_add(
                    "store.disk.snap.orphan_removed",
                    rep.removed as u64,
                    file!(),
                    line!(),
                );
            });
            owl_shared::log_warn!(
                "store",
                "盘死文件清点:删除未入账快照 {} 个 / {} MiB（不在盘账 = 引擎不可达）",
                rep.removed,
                rep.bytes_freed >> 20
            );
        }
        if rep.remaining_bytes > 0 {
            owl_shared::log_warn!(
                "store",
                "盘死文件清点:仍有 {} MiB 删不掉（权限/忙），下轮再试",
                rep.remaining_bytes >> 20
            );
        }
        Ok(())
    }

    /// **盘层快照的删除收尾**(重挂 / 丢弃旧身份;2026-10-23)。
    ///
    /// 时机纪律:必须在 `execute_begin` **最前**、任何快照恢复之前 ——
    /// 删后新链的恢复键可能就落在盘层,`snap_ensure_resident` 按**新键**
    /// 回灌,而盘上文件还叫旧名。
    ///
    /// 失败语义(响亮):重挂失败 = 账/盘不平 ⇒ 上抛(不静默当“重挂过了”);
    /// 丢弃失败由 [`crate::disk_io::remove_files`] 自报(文件不在也算腾出)。
    pub(crate) async fn execute_snap_disk_ops(&mut self, ops: &[SnapDiskOp]) -> Result<()> {
        if ops.is_empty() {
            return Ok(());
        }
        if !self.bank.snap_disk_enabled() {
            return Err(ModelError::EngineInvariant {
                what: format!("盘层快照收尾:未接盘层却有 {} 张票", ops.len()),
            });
        }
        let mut rekeyed = 0usize;
        for op in ops {
            match op {
                SnapDiskOp::Rekey { old, new } => {
                    // **幂等门（2026-11-24 现场）**：同一次 leave-gap 可能为
                    // “后缀边界恢复点”重复出同一张 old→new 票；第一张已把
                    // 盘文件与状态账换到 new 后，第二张再 plan 就撞
                    // `身份未登记:盘层重挂 ... 不在账`。old 已不在账但 new
                    // 已在账/已在盘 = 已落，跳过（不是丢票）。
                    let (old_state, new_state, disk_old, disk_new) = (
                        self.bank.state_locate(*old),
                        self.bank.state_locate(*new),
                        self.bank.snap_disk_contains(*old),
                        self.bank.snap_disk_contains(*new),
                    );
                    // 重复票：new 已经落账/落盘 ⇒ 幂等跳过。
                    if new_state.is_some() || disk_new {
                        owl_shared::log_warn!(
                            "img-evict",
                            "盘层重挂幂等跳过:{old:?} → {new:?} 的 new 已在账/盘(重复票)"
                        );
                        continue;
                    }
                    // **缺旧票**（2026-11-26 盘层幽灵防复发）：old 不在任何账
                    // 或盘上已无文件时，重挂无内容可搬；直接丢票并 WARN。
                    // 旧行为 `plan_rekey_snap_disk(...)?` 会让整个 turn 500；
                    // 快照只是缓存资产，缺一张不该杀请求。
                    if old_state.is_none() || !disk_old {
                        owl_shared::log_warn!(
                            "img-evict",
                            "盘层重挂丢票:{old:?} 不在状态账(或盘上无文件),{new:?} 也未落账；跳过该快照(不影响本轮文本)"
                        );
                        continue;
                    }
                    let (from, to) = match self.bank.plan_rekey_snap_disk(*old, *new) {
                        Ok(p) => p,
                        Err(owl_store::StoreError::Busy(_)) => {
                            // A1 安全门：共享 key 不重挂；旧 key 留给其他 holder。
                            owl_shared::log_warn!(
                                "img-evict",
                                "盘层重挂跳过共享键:{old:?} → {new:?}"
                            );
                            continue;
                        }
                        Err(e) => return Err(e.into()),
                    };
                    match crate::disk_io::rename_block(from, to).await {
                        Ok(()) => {
                            self.bank.commit_rekey_snap_disk(*old, *new)?;
                            rekeyed += 1;
                        }
                        Err(e) => {
                            // 文件改名失败 ⇒ 账不动(旧键仍有效,只是新链身份缺条目)
                            owl_shared::log_warn!("img-evict", "盘层快照重挂失败:{e}");
                        }
                    }
                }
            }
        }
        owl_shared::log_info!("img-evict", "盘层快照收尾:重挂 {} 条", rekeyed);
        Ok(())
    }

    /// 清理一次“最后 holder 已释放”的物理残留。
    fn finish_snap_drop<D: owl_iface::contract::DeviceClient>(
        &mut self,
        device: &mut crate::running::DeviceSet<D>,
        key: owl_store::SnapKey,
        drop: owl_store::SnapAssetDrop,
    ) -> Result<()> {
        if let Some(path) = drop.disk_path {
            // store 已出账；文件删除归磁盘 I/O 面，下个安全点统一 unlink。
            self.host.enqueue_unlink(path);
        }
        let tier = drop.tier;
        let bytes = drop.bytes;
        if tier == owl_store::Tier::Gpu {
            let slot = device.dev.pool.snap_slot_of(key).ok_or_else(|| {
                ModelError::Msg(format!("快照 {key:?} 在设备层但池内无槽(账/槽不平)"))
            })?;
            device.dev.pool.snap_clear_slot(slot);
            if let Some(pr) = device.peer.as_mut() {
                pr.pool.snap_clear_slot(slot);
            }
        }
        owl_shared::log_debug!("snap", "淘汰 {key:?}(tier={tier:?}, {bytes} B)");
        Ok(())
    }

    /// **给 turn 加硬 pin**（A3）：capture/restore 目标在 turn 内不可淘汰。
    pub(crate) fn pin_snap_for_turn(&mut self, turn: u64, key: owl_store::SnapKey) -> Result<()> {
        let _ = self.bank.pin_snap_for_turn(turn, key)?;
        Ok(())
    }

    /// A5：若本次释放是最后一个 holder 且 key 在设备层，先校验池槽存在。
    fn preflight_last_snap_slot<D: owl_iface::contract::DeviceClient>(
        &self,
        device: &crate::running::DeviceSet<D>,
        key: owl_store::SnapKey,
        holder: owl_store::SnapHolder,
    ) -> Result<()> {
        if self.bank.state_locate(key) == Some(owl_store::Tier::Gpu)
            && !self.bank.snap_has_other_holders(key, holder)
            && device.dev.pool.snap_slot_of(key).is_none()
        {
            return Err(ModelError::Msg(format!(
                "快照 {key:?} 最后一个 holder 释放前池内无槽(账/槽不平)"
            )));
        }
        Ok(())
    }

    /// **释放 turn 硬 pin**（A3）：最后一个 holder 才清内容。
    pub(crate) fn release_snap_for_turn<D: owl_iface::contract::DeviceClient>(
        &mut self,
        device: &mut crate::running::DeviceSet<D>,
        turn: u64,
        key: owl_store::SnapKey,
    ) -> Result<()> {
        self.preflight_last_snap_slot(device, key, owl_store::SnapHolder::Turn(turn))?;
        let release = match self.bank.release_snap_for_turn(turn, key) {
            Ok(r) => r,
            Err(owl_store::StoreError::Unknown(_)) => {
                if let Some(slot) = device.dev.pool.snap_slot_of(key) {
                    device.clear_snap_slot(key, slot);
                }
                owl_shared::metrics::with_metrics_store(|m| {
                    m.counter_add("store.snap.release.idempotent", 1, file!(), line!());
                });
                owl_shared::log_warn!("snap", "release-turn-snap 幂等: {key:?} 已不在账");
                return Ok(());
            }
            Err(e) => return Err(e.into()),
        };
        if let Some(drop) = release.dropped {
            self.finish_snap_drop(device, key, drop)?;
        }
        Ok(())
    }

    /// 替换 turn 的 `last_snap` pin：先 pin 新键，再释放旧键，避免中间空窗。
    pub(crate) fn replace_turn_snap<D: owl_iface::contract::DeviceClient>(
        &mut self,
        device: &mut crate::running::DeviceSet<D>,
        turn: u64,
        old: Option<owl_store::SnapKey>,
        new: Option<owl_store::SnapKey>,
    ) -> Result<()> {
        if old == new {
            return Ok(());
        }
        if let Some(key) = new {
            self.pin_snap_for_turn(turn, key)?;
        }
        if let Some(key) = old {
            self.release_snap_for_turn(device, turn, key)?;
        }
        Ok(())
    }

    /// turn 终局兜底：释放该 turn 名下所有快照 pin。
    pub(crate) fn release_turn_snaps<D: owl_iface::contract::DeviceClient>(
        &mut self,
        device: &mut crate::running::DeviceSet<D>,
        turn: u64,
    ) -> Result<()> {
        for key in self.bank.turn_snap_keys(turn) {
            self.release_snap_for_turn(device, turn, key)?;
        }
        Ok(())
    }

    /// **A5：store 三层账 + 设备槽对账**（返回不一致项；空 = 干净）。
    pub(crate) fn check_snapshot_invariants<D: owl_iface::contract::DeviceClient>(
        &self,
        device: &crate::running::DeviceSet<D>,
    ) -> Vec<String> {
        let mut out = self.bank.check_snapshot_invariants();
        for (key, tier) in self.bank.snapshot_tiers() {
            if tier != owl_store::Tier::Gpu {
                continue;
            }
            if device.dev.pool.snap_slot_of(key).is_none() {
                out.push(format!("state=Gpu 但 rank0 无槽: {key:?}"));
            }
        }
        for key in device.dev.pool.snap_keys() {
            if self.bank.state_locate(key) != Some(owl_store::Tier::Gpu) {
                out.push(format!(
                    "rank0 槽有 key 但 state 非 Gpu({:?}): {key:?}",
                    self.bank.state_locate(key)
                ));
            }
        }
        if let Some(peer) = device.peer.as_ref() {
            for (key, tier) in self.bank.snapshot_tiers() {
                if tier != owl_store::Tier::Gpu {
                    continue;
                }
                if peer.pool.snap_slot_of(key).is_none() {
                    out.push(format!("state=Gpu 但 rank1 无槽: {key:?}"));
                }
            }
            for key in peer.pool.snap_keys() {
                if self.bank.state_locate(key) != Some(owl_store::Tier::Gpu) {
                    out.push(format!(
                        "rank1 槽有 key 但 state 非 Gpu({:?}): {key:?}",
                        self.bank.state_locate(key)
                    ));
                }
            }
        }
        out
    }

    /// A5 对账 + **配对收口**（2026-12-20）。
    ///
    /// 旧行为：不一致只 WARN + 指标，不改 turn。问题在**孤儿快照**这一项：
    /// 快照在账、它的 KV 边界已不在树/盘 ⇒ 按成对律**永不可召回**，却仍占着
    /// 设备快照槽。而 store 的对账（`reconcile_snapshot_layers(drop_unpaired)`）
    /// 对 `Tier::Gpu` 明确写着"设备槽的最终释放归 engine" —— engine 这边
    /// **从来没人清** ⇒ 孤儿越积越多、把槽位逼满（实测一次 boot 26,490 项、
    /// `快照槽挤兑 ⇒ 强制丢弃旧快照` 224 次，正是这堆孤儿在挤别人的快照）。
    ///
    /// 现在按成对律真清：第一步 Host/Disk 交给 store 对账（它负责卸载内容/出账），
    /// 第二步把**所有剩余孤儿**（含仍挂着会话软 holder 的）走**强制** drop
    /// （`plan_drop_snap_forced` + `commit_drop_snap`）：边界都没了，软 holder
    /// 也变不出内容来，留着只占设备槽并把下一轮准入逼去挤别人的快照。
    /// 定级看结果：收干净打 INFO（已完成的收口），收不干净才 WARN。
    pub(crate) fn audit_snapshot_invariants<D: owl_iface::contract::DeviceClient>(
        &mut self,
        device: &mut crate::running::DeviceSet<D>,
        // **只在该 turn 的 KV 链已发布之后才允许强制作废带 holder 的孤儿**
        // （设计 §3.4：capture 早于树发布，不能在 capture 时要求树里已有边界）。
        // turn 收尾/中断之后为 true；idle 维护（Maintain）期间为 false
        // —— 那时带 Turn pin 的快照可能只是“边界还没发布”。
        force_held: bool,
    ) {
        let issues = self.check_snapshot_invariants(device);
        if issues.is_empty() {
            return;
        }
        owl_shared::metrics::with_metrics_store(|m| {
            m.counter_add(
                "store.snap.invariant_violation",
                issues.len() as u64,
                file!(),
                line!(),
            );
        });
        // ── 收口 ──
        // ① Host/Disk 层：store 自己会卸载内容并出账（`drop_unpaired=true`）。
        let mut collected = 0usize;
        match self.bank.reconcile_snapshot_layers(true) {
            Ok((_repaired, fixed)) => collected += fixed,
            Err(e) => owl_shared::log_warn!("store", "孤儿快照对账（宿主/盘）失败: {e}"),
        }
        // ② 设备层（以及 ① 没收走的层）：孤儿 = KV 边界已不在树/盘 ⇒ 按成对律
        //    **永不可召回**。
        //
        //    **不看 holder**（2026-12-21）：软 holder 表达的是"还想复用"的愿望，
        //    而没有边界就没有可复用的内容；旧实现见 holder 就跳过，结果长会话里
        //    每轮留 3~4 张死快照、4 槽档被直接占满（实测 churn 1.4~2.0/请求，
        //    `快照槽挤兑 ⇒ 强制丢弃旧快照` 去挤别人的快照）。
        //
        //    走**强制** drop：`plan_drop_snap_forced` 跳过 holder 判据、
        //    `commit_drop_snap` 连 holder 一起失效 ⇒ 槽/账/内容一步收干净，
        //    不会留下「state=Gpu 但无槽」半态（那正是 2026-12-20 版只报警不清的
        //    代价）。槽必须先清再出账：出账后 `snap_slot_of` 就查不到槽了。
        for (key, _tier) in self.bank.snap_orphans() {
            if !force_held && self.bank.snap_holder_count(key).is_some_and(|n| n > 0) {
                owl_shared::log_debug!(
                    "store",
                    "孤儿快照 {key:?} 仍被持有 ⇒ 本轮跳过（边界可能尚未发布）"
                );
                continue;
            }
            match self.drop_snap_asset_for_admit(device, key, /*force=*/true) {
                Ok(()) => collected += 1,
                Err(e) => owl_shared::log_warn!("store", "孤儿快照 {key:?} 收口失败: {e}"),
            }
        }
        if collected > 0 {
            owl_shared::metrics::with_metrics_store(|m| {
                m.counter_add("store.snap.orphan_dropped", collected as u64, file!(), line!());
            });
        }
        // 定级看**结果**：收干净 = INFO（已完成的收口，不是待办）；剩下 = WARN。
        let rest = self.check_snapshot_invariants(device);
        if rest.is_empty() {
            owl_shared::log_info!(
                "store",
                "快照对账：失配 {} 项已收口（KV 边界已丢的孤儿快照强制作废 {collected} 项，槽位/账/holder 同步释放）",
                issues.len()
            );
        } else {
            owl_shared::log_warn!(
                "store",
                "快照账/槽对账仍不一致 {} 项（收口 {collected} 项后）: {}",
                rest.len(),
                rest.iter()
                    .take(8)
                    .cloned()
                    .collect::<Vec<_>>()
                    .join(" ｜ ")
            );
        }
    }

    /// **释放会话快照引用**（A2）：最后一个 holder 才清内容。
    pub(crate) fn release_snap_for_session<D: owl_iface::contract::DeviceClient>(
        &mut self,
        device: &mut crate::running::DeviceSet<D>,
        session_id: u64,
        key: owl_store::SnapKey,
    ) -> Result<()> {
        self.preflight_last_snap_slot(device, key, owl_store::SnapHolder::Session(session_id))?;
        let release = match self.bank.release_snap_for_session(session_id, key) {
            Ok(r) => r,
            Err(owl_store::StoreError::Unknown(_)) => {
                // 键已不在账 = 旧引用；清掉可能的设备镜像槽，按幂等处理。
                if let Some(slot) = device.dev.pool.snap_slot_of(key) {
                    device.clear_snap_slot(key, slot);
                }
                owl_shared::metrics::with_metrics_store(|m| {
                    m.counter_add("store.snap.release.idempotent", 1, file!(), line!());
                });
                owl_shared::log_warn!("snap", "release-snap 幂等: {key:?} 已不在账");
                return Ok(());
            }
            Err(e) => return Err(e.into()),
        };
        if let Some(drop) = release.dropped {
            self.finish_snap_drop(device, key, drop)?;
        }
        Ok(())
    }

    /// **准入替换**:整体释放一条无主快照资产(设备槽 + 宿主/盘 + 状态账)。
    ///
    /// A2 起有 holder 的 key 必须先走 [`Self::release_snap_for_session`]；
    /// 本函数只接“已无 holder”的 drop 票，持 holder 调用会响亮拒。
    ///
    /// `force`（2026-12-04 用户裁决）：**加速面不许拒绝服务** —— 设备槽回灌
    /// 挤兑时丢一张旧快照腾位，即便它还挂着 idle 会话的软 holder。硬面（本次
    /// 恢复键 / 活跃 turn 的 `last_snap`）由调用方先剔除，本函数不猜。
    pub(crate) fn drop_snap_asset_for_admit<D: owl_iface::contract::DeviceClient>(
        &mut self,
        device: &mut crate::running::DeviceSet<D>,
        key: owl_store::SnapKey,
        force: bool,
    ) -> Result<()> {
        // A5：先 plan（零副作用）→ 校验设备槽 → 再 commit 删状态。
        let planned = if force {
            self.bank.plan_drop_snap_forced(key)
        } else {
            self.bank.plan_drop_snap(key)
        };
        let plan = match planned {
            Ok(p) => p,
            Err(owl_store::StoreError::Unknown(_)) => {
                if let Some(slot) = device.dev.pool.snap_slot_of(key) {
                    device.clear_snap_slot(key, slot);
                }
                owl_shared::metrics::with_metrics_store(|m| {
                    m.counter_add("store.snap.drop.idempotent", 1, file!(), line!());
                });
                owl_shared::log_warn!("snap", "drop-snap 幂等: {key:?} 已不在账，跳过");
                return Ok(());
            }
            Err(e) => return Err(e.into()),
        };
        if plan.tier == owl_store::Tier::Gpu && device.dev.pool.snap_slot_of(key).is_none() {
            // 账说设备层、槽却已不在 ⇒ 内容是**结构性不可达**（槽是唯一读取路径）。
            // 这是加速面的不变量失守，绝不许升级成拒服务（2026-12-04 用户裁决）：
            // 强制出账收口，响亮记一笔，调用方照常继续。
            let forced = match self.bank.plan_drop_snap_forced(key) {
                Ok(p) => p,
                // 已经被别人出账/本来就不在账：幂等收口。
                Err(owl_store::StoreError::Unknown(_)) => return Ok(()),
                Err(e) => return Err(e.into()),
            };
            let drop = self.bank.commit_drop_snap(&forced)?;
            if let Some(path) = drop.disk_path {
                self.host.enqueue_unlink(path);
            }
            owl_shared::metrics::with_metrics_store(|m| {
                m.counter_add("store.snap.drop.slot_lost", 1, file!(), line!());
            });
            owl_shared::log_warn!(
                "store",
                "快照 {key:?} 账在设备层但池内无槽 ⇒ 按孤儿收口（内容不可达；不拒服务）"
            );
            return Ok(());
        }
        let drop = self.bank.commit_drop_snap(&plan)?;
        self.finish_snap_drop(device, key, drop)
    }

    /// **快照下沉**(设备槽 → 宿主;一条 swap 搬 N 片)。
    ///
    /// ⚠️ 宿主梯满时由 **store 政策**先逐最冷条目(见 `plan_snap_offload`)——
    /// 逐出量在此上报(store 零日志依赖:`evicted_bytes` 差分)。
    pub(crate) async fn snap_offload<D: owl_iface::contract::DeviceClient>(
        &mut self,
        device: &mut crate::running::DeviceSet<D>,
        key: owl_store::SnapKey,
        slot: u32,
    ) -> Result<()> {
        // **层层卸载**：设备快照 → Host 之前，Host 没有空槽时先把最冷
        // Host 快照 Host→Disk；不能直接在 `plan_snap_offload` 里 Drop。
        // 只有盘也放不下（spill 返回 false/候选耗尽）才回落到 store 的最后
        // Drop 臂。
        if self.bank.snap_host_free_slots()? == 0 {
            let candidates = self.bank.snap_host_spill_candidates(&[key], 1);
            let mut spilled = 0usize;
            for victim in candidates {
                let (bank, host) = (&mut self.bank, &mut self.host);
                match crate::mem::disk_runtime::spill_snap(bank, host.disk_mut(), victim, &[]).await
                {
                    Ok(true) => {
                        spilled += 1;
                        owl_shared::log_debug!(
                            "snap-move",
                            "host-full:spill {victim:?} Host→Disk (target={key:?})"
                        );
                        if self.bank.snap_host_free_slots()? > 0 {
                            break;
                        }
                    }
                    Ok(false) => break,
                    Err(e) => return Err(e),
                }
            }
            if spilled == 0 {
                owl_shared::log_warn!(
                    "store",
                    "快照下沉前 Host 满且无可溢写快照(target={key:?})：交给最后 Drop 臂"
                );
            }
        }
        let ev0 = self.bank.snap_host_evicted_bytes();
        let (pieces, table) = self.bank.plan_snap_offload(key, slot)?;
        let table = match device
            .swap_all_ranks(
                self.bank.world().max(1),
                owl_iface::contract::SwapDir::Out,
                &pieces,
                table,
            )
            .await
        {
            Ok(t) => t,
            Err(e) => {
                self.bank.abort_snap_offload(key);
                return Err(e);
            }
        };
        self.bank.commit_snap_offload(key, table)?;
        let ev = self.bank.snap_host_evicted_bytes().saturating_sub(ev0);
        if ev > 0 {
            owl_shared::metrics::with_metrics_store(|m| {
                m.counter_add("store.snap.host_evict_bytes", ev, file!(), line!());
            });
            owl_shared::log_debug!(
                "store",
                "宿主梯满 ⇒ 逐最冷快照 {ev}B(政策 = 与 KV 腿同一份 EvictPolicy;被逐边界从此不可复用)"
            );
        }
        owl_shared::metrics::with_metrics_store(|m| {
            m.counter_add("store.snap.out", 1, file!(), line!());
            m.counter_add(
                "store.snap.out.bytes",
                self.bank.snap_bytes() as u64,
                file!(),
                line!(),
            );
        });
        // **大页提示可观测面**(2026-10-19):宿主块若未拿到大页,冷写回到 4KiB
        // 缺页速度(159 MiB 约 80ms vs 12ms)⇒ 不许静默(指标 + 首次点名)。
        let hint_fail = self.bank.snap_host_hint_failures();
        if hint_fail > 0 {
            owl_shared::metrics::with_metrics_store(|m| {
                m.counter_add("store.host.hint_fail", hint_fail as u64, file!(), line!());
            });
            owl_shared::log_debug!(
                "store",
                "宿主块大页提示未生效 {hint_fail} 块:冷写按 4KiB 缺页(下沉会更慢;查 THP 姿态 /sys/kernel/mm/transparent_hugepage/enabled)"
            );
        }
        Ok(())
    }

    /// **快照回灌**(宿主 → 设备槽;一条 swap 搬 N 片)。
    pub(crate) async fn snap_onload<D: owl_iface::contract::DeviceClient>(
        &mut self,
        device: &mut crate::running::DeviceSet<D>,
        key: owl_store::SnapKey,
        slot: u32,
    ) -> Result<()> {
        let (pieces, table) = self.bank.plan_snap_onload(key, slot)?;
        let table = match device
            .swap_all_ranks(
                self.bank.world().max(1),
                owl_iface::contract::SwapDir::In,
                &pieces,
                table,
            )
            .await
        {
            Ok(t) => t,
            Err(e) => {
                // 台子随失败的 connector 消失 ⇒ 内容已丢 ⇒ 条目一并删
                if let Err(ae) = self.bank.abort_snap_onload(key) {
                    owl_shared::log_error!("store-rollback", "回滚再失败(原错误仍上抛):{ae}");
                }
                return Err(e);
            }
        };
        self.bank.commit_snap_onload(key, table)?;
        device.dev.pool.snap_place(slot, key);
        // **TP:peer 的池槽索引同刻对齐**(物理槽由 swap 两 rank 同步写入;
        // 索引不镜像 ⇒ 后续逐出/复用判据在两侧漂移)
        if let Some(pr) = device.peer.as_mut() {
            pr.pool.snap_place(slot, key);
        }
        // **触达入 store 账**(§30.6-②):store 的 `last_use` 是出序输入;
        // 池的 `last_use` 只是物理面。两处同刻更新 ⇒ 判据与池不再漂。
        self.bank.touch_snap(key);
        owl_shared::metrics::with_metrics_store(|m| {
            m.counter_add("store.snap.in", 1, file!(), line!());
            m.counter_add(
                "store.snap.in.bytes",
                self.bank.snap_bytes() as u64,
                file!(),
                line!(),
            );
        });
        Ok(())
    }

    /// 按 v4 规则重算活跃 turn 的 Tail/History 布局，删除不在目标集合里的
    /// 旧持久键（当前正在拍的最新尾已加入布局，不会被删）。
    pub(crate) async fn reconcile_active_snap_layout<D: owl_iface::contract::DeviceClient>(
        &mut self,
        ingress: &mut crate::running::Ingress,
        device: &mut crate::running::DeviceSet<D>,
    ) -> Result<usize> {
        let (turn_id, session_id, old_points, old_keys, old_tail, cached_start) = {
            let act = ingress.active_turn()?;
            (
                act.id,
                act.session_id,
                act.msg_snaps.clone(),
                act.msg_snap_keys.clone(),
                act.last_snap_at.zip(act.last_snap),
                act.cached_start,
            )
        };
        let layout = {
            // **树形布局（账本唯一产地）**：分叉边界 / 残影剪枝 / 密度降级 /
            // 锚点缺口全在 store 算；这里给"执行副本"（本 turn 已拍的点与键）
            // 与本轮 prefill 起点（`cached_start`）。
            let page = device.page();
            let prompt_end = ingress.active_turn()?.prompt_ids.len() / page * page;
            let tail_at = old_tail
                .map(|(at, _)| at)
                .filter(|at| *at > prompt_end)
                .unwrap_or(prompt_end);
            self.bank.plan_snap_layout_over(
                session_id,
                page,
                tail_at,
                cached_start,
                &old_points,
                Some((&old_points, &old_keys)),
            )
        };
        let mut new_keys =
            crate::serve::session::carry_msg_snap_keys(&old_points, &old_keys, &layout.points);
        if let Some((at, key)) = old_tail {
            if let Ok(i) = layout.points.binary_search(&at) {
                if new_keys[i].is_none() {
                    new_keys[i] = Some(key);
                }
            }
        }
        let mut reclassified = 0usize;
        for i in 0..new_keys.len() {
            let Some(key) = new_keys[i] else { continue };
            if self
                .bank
                .reclassify_snap_for_session(session_id, key, layout.roles[i])
            {
                reclassified += 1;
            } else {
                new_keys[i] = None;
            }
        }
        // **锚点缺口（账本口径）**：`missing_anchors` 由 store 按"本应能拍却
        // 没拍到"算好；这里只上报，不重算判据。
        let missing_forks = layout.missing_anchors;
        if missing_forks > 0 {
            owl_shared::metrics::with_metrics_store(|m| {
                m.counter_add(
                    "store.snap.anchor.missing",
                    missing_forks as u64,
                    file!(),
                    line!(),
                );
            });
            owl_shared::log_warn!(
                "snap",
                "分叉锚点缺失:{missing_forks} 张（session={session_id:#x}；本应可拍却未拍到）"
            );
        }
        let keep: std::collections::BTreeSet<owl_store::SnapKey> =
            new_keys.iter().flatten().copied().collect();
        // **按布局对本会话的快照库存对账**（账本规则）：引擎手里只有本 turn
        // 的 `msg_snap_keys`，早先几轮被挤出布局的键仍挂在账本上（会话 holder）
        // ⇒ 会以"计划外资产"身份把 KV 挤走（2026-12-03 规模实测：27 张 vs 计划 3 张）。
        let keep_vec: Vec<owl_store::SnapKey> = keep.iter().copied().collect();
        let drop_keys: std::collections::BTreeSet<owl_store::SnapKey> = self
            .bank
            .snap_inventory_excess(session_id, &keep_vec)
            .into_iter()
            .collect();
        let mut dropped = 0usize;
        for key in drop_keys {
            if self.bank.state_locate(key).is_none() {
                continue;
            }
            // **布局外的旧键必须真出账，不能只 displace**（2026-12-01 复测）：
            // `displace_snap_for_admit` 只是把 victim 搬到 Host/Disk，键仍在
            // `StateStore` 里，仍计入 `session_live`；于是新布局的尾快照
            // 每次 capture 都会 Replace 当前布局里的 History/Tail，最终把
            // `msg_snap_keys` 逐空。旧键已不在“尾 N + 均匀 History”集合里，
            // 其 KV 即使还在也不再是当前布局的复用边界 —— 这里直接出账。
            self.release_snap_for_session(device, session_id, key)?;
            dropped += 1;
        }
        // 最新实际在账的 Tail 才是尾锚点；布局中尚未拍到的尾部点不回填
        // `last_snap`（否则会指向已删/不存在的键）。
        let mut last_actual: Option<(usize, owl_store::SnapKey)> = None;
        for i in (0..new_keys.len()).rev() {
            if let Some(key) = new_keys[i] {
                last_actual = Some((layout.points[i], key));
                break;
            }
        }
        // A3：last_snap 换键 ⇒ 替换 Turn pin（先 pin 新，再释放旧）。
        self.replace_turn_snap(
            device,
            turn_id,
            old_tail.map(|(_, key)| key),
            last_actual.map(|(_, key)| key),
        )?;
        {
            let act = ingress.active_turn_mut()?;
            act.msg_snaps = layout.points;
            act.msg_snap_roles = layout.roles;
            act.msg_snap_keys = new_keys;
            act.last_snap = last_actual.map(|(_, key)| key);
            act.last_snap_at = last_actual.map(|(at, _)| at);
        }
        if reclassified > 0 || dropped > 0 {
            owl_shared::metrics::with_metrics_store(|m| {
                m.counter_add("snap.layout.recomputed", 1, file!(), line!());
                m.counter_add("snap.history.evicted", dropped as u64, file!(), line!());
            });
        }
        Ok(dropped)
    }

    /// **准入替换时优先保内容**（2026-11-27 ABA 修复）。
    ///
    /// `admit_snap` 的 `Replace` 只描述“设备槽要腾一个”，不代表内容该丢。
    /// Durable 快照必须先去宿主/磁盘；只有 offload 失败才回退到真丢。
    /// 旧实现直接 `drop_snap_asset_for_admit`，B 进场时会把 A 的 tail 快照
    /// 逐掉 ⇒ A 的 KV 单独留在设备/宿主也无法复用，ABA 回到 A 必然 miss。
    pub(crate) async fn displace_snap_for_admit<D: owl_iface::contract::DeviceClient>(
        &mut self,
        device: &mut crate::running::DeviceSet<D>,
        session_id: u64,
        key: owl_store::SnapKey,
    ) -> Result<()> {
        let durable = self.bank.snap_durability(key) == Some(owl_store::SnapDurability::Durable);
        if durable {
            if let Some(slot) = device.dev.pool.snap_slot_of(key) {
                // **账说 Host/Disk、池里却还绑着设备槽 = 镜像残留**。
                // 内容已经在更冷层，直接释放设备槽即可；再调 `snap_offload`
                // 会报“已在宿主层”，旧兜底随后把这条快照真的丢了，下一轮
                // restore 就撞 `身份未登记`（ABAB 实测）。
                match self.bank.state_locate(key) {
                    Some(owl_store::Tier::Host) | Some(owl_store::Tier::Disk) => {
                        device.clear_snap_slot(key, slot);
                        owl_shared::metrics::with_metrics_store(|m| {
                            m.counter_add("store.snap.admit.stale_slot", 1, file!(), line!());
                        });
                        return Ok(());
                    }
                    _ => {}
                }
                match self.snap_offload(device, key, slot).await {
                    Ok(()) => {
                        // A7：下沉成功后设备槽必须释放；否则 state=Host 但
                        // pool 槽仍绑着 key，形成“槽有 key / state 非 Gpu”的半态。
                        device.dev.pool.snap_clear_slot(slot);
                        if let Some(pr) = device.peer.as_mut() {
                            pr.pool.snap_clear_slot(slot);
                        }
                        owl_shared::metrics::with_metrics_store(|m| {
                            m.counter_add("store.snap.admit.offloaded", 1, file!(), line!());
                        });
                        owl_shared::log_debug!(
                            "snap",
                            "准入替换:快照 {key:?} 先下沉宿主(不丢内容;ABA/长前缀复用面)"
                        );
                        return Ok(());
                    }
                    Err(e) => {
                        // 已经落到 Host 的镜像残留：清槽保留内容，不许 drop。
                        if format!("{e}").contains("已在宿主层") {
                            device.clear_snap_slot(key, slot);
                            return Ok(());
                        }
                        owl_shared::log_warn!(
                            "snap",
                            "准入替换:快照 {key:?} 下沉失败（回退丢弃）: {e}"
                        );
                    }
                }
            }
        }
        // A2：victim 仍被当前会话持有；释放该引用，最后一个 holder 才清内容。
        if self.bank.snap_holder_count(key).is_some_and(|n| n > 0) {
            if session_id == owl_store::policy::NO_SESSION {
                owl_shared::log_warn!(
                    "snap",
                    "准入替换: {key:?} 有 holder 但当前无 session，跳过释放"
                );
                return Ok(());
            }
            return self.release_snap_for_session(device, session_id, key);
        }
        self.drop_snap_asset_for_admit(device, key, false)
    }
}
