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

    /// **宿主快照块预热回补**（idle 面）：每次只补差额，不重复分配。
    ///
    /// boot 已预热的块被 prefill 下沉消耗后，在空闲面补回；这样下一次
    /// prefill 槽满时仍能从 free list 直接拿热块，而不是走大块分配/缺页。
    pub(crate) fn prewarm_snap_host(&mut self, target: usize) {
        self.prewarm_snap_host_step(target, usize::MAX);
    }

    /// 同上，但本次最多新建 `max_new` 块（turn 收尾用，避免尾延迟一次付满）。
    pub(crate) fn prewarm_snap_host_step(&mut self, target: usize, max_new: usize) {
        if target == 0 || max_new == 0 {
            return;
        }
        let have = self.bank.snap_host_free_buffers();
        let want = have.saturating_add(max_new).min(target);
        if want <= have {
            return;
        }
        // 宿主层没有额外预算时不再试分配（否则每 turn 一条 WARN）。
        if self.bank.snap_host_free_slots() <= have {
            return;
        }
        let made = self.bank.prewarm_snap_host(want);
        match made {
            Ok(0) => {}
            Ok(n) => {
                owl_shared::metrics::with_metrics_store(|m| {
                    m.counter_add("store.snap.host_prewarm", n as u64, file!(), line!());
                });
                owl_shared::log_debug!(
                    "store",
                    "宿主快照块回补:本次新建 {n} 块(目标 {want}/{target}，原有 {have})"
                );
            }
            Err(e) => owl_shared::log_warn!("store", "宿主快照块回补失败(继续): {e}"),
        }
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
                    let (from, to) = self.bank.plan_rekey_snap_disk(*old, *new)?;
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

    /// **准入替换**:整体释放一条快照资产(设备槽 + 宿主/盘 + 状态账)。
    ///
    /// store 只持账,不持设备句柄 ⇒ 设备槽的清理留在引擎(两 rank 镜像)。
    /// 账在设备层但池内无槽 = 账/槽不平,响亮拒(不静默丢)。
    pub(crate) fn drop_snap_asset_for_admit<D: owl_iface::contract::DeviceClient>(
        &mut self,
        device: &mut crate::running::DeviceSet<D>,
        key: owl_store::SnapKey,
    ) -> Result<()> {
        let drop = match self.bank.drop_snap_asset(key) {
            Ok(d) => d,
            Err(owl_store::StoreError::Unknown(_)) => {
                // **drop 语义幂等**（2026-12-02 SnapKey 现场）：另一个
                // admission/idle 路径已把同键出账时，这里的目标（内容不在账）
                // 已经达成；再报 500 会把整个 turn 弃置。清掉可能残留的设备
                // 镜像槽后按已删除返回；恢复路径（set_tier/onload）仍然响亮。
                if let Some(slot) = device.dev.pool.snap_slot_of(key) {
                    device.clear_snap_slot(key, slot);
                }
                owl_shared::metrics::with_metrics_store(|m| {
                    m.counter_add("store.snap.drop.idempotent", 1, file!(), line!());
                });
                owl_shared::log_warn!("snap", "drop-snap 幂等: {key:?} 已不在账（并发淘汰），跳过");
                return Ok(());
            }
            Err(e) => return Err(e.into()),
        };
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
        owl_shared::log_debug!("snap", "准入替换:淘汰 {key:?}(tier={tier:?}, {bytes} B)");
        Ok(())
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
                self.bank.abort_snap_onload(key);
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
        boot: &crate::running::BootCtx,
    ) -> Result<usize> {
        let (old_points, old_keys, old_tail) = {
            let act = ingress.active_turn()?;
            (
                act.msg_snaps.clone(),
                act.msg_snap_keys.clone(),
                act.last_snap_at.zip(act.last_snap),
            )
        };
        let layout = crate::msg_boundary::plan_snap_layout(
            &old_points,
            boot.cfg.knobs.snap_tail_keep,
            boot.cfg.knobs.snap_session_cap,
        );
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
            if self.bank.reclassify_snap(key, layout.roles[i]) {
                reclassified += 1;
            } else {
                new_keys[i] = None;
            }
        }
        let keep: std::collections::BTreeSet<owl_store::SnapKey> =
            new_keys.iter().flatten().copied().collect();
        let mut drop_keys: std::collections::BTreeSet<owl_store::SnapKey> =
            std::collections::BTreeSet::new();
        for key in old_keys.iter().flatten().copied() {
            if !keep.contains(&key) {
                drop_keys.insert(key);
            }
        }
        if let Some((_, key)) = old_tail {
            if !keep.contains(&key) {
                drop_keys.insert(key);
            }
        }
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
            self.drop_snap_asset_for_admit(device, key)?;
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
        self.drop_snap_asset_for_admit(device, key)
    }
}
