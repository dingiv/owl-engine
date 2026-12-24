//! **快照拍摄（Engine 跨域方法）**：边界/游标快照的准入、选槽、双 rank 镜像与登记。
//!
//! 单域状态直接挂 Engine 字段；这里只保留必须跨域协调的方法。

use super::*;

impl<D: DeviceClient> crate::engine::Engine<D> {
    /// **在指定边界拍一张快照**(单一产地:正常 prefill/decode 边界与"中断补拍"
    /// 共用这一份 —— 槽位选择 / 双 rank 镜像 / 登记账簿 / 保护面全在此)。
    ///
    /// `key` = 边界块的内容身份;`full_blocks` = 该边界对应的整块数(记账口径)。
    /// 返回 `true` = 快照已在账(含同键 Touch);`false` = 准入 Skip(未拷贝)。
    pub(crate) async fn capture_snap_at_boundary(   // FIXME: 这一段这一段函数有一段东西应该是可以下沉的啊。
        &mut self,
        sid: u64,
        key: owl_store::SnapKey,
        full_blocks: usize,
        durability: owl_store::protocol::SnapDurability,
        role: owl_store::protocol::SnapRole,
    ) -> Result<bool> {
        let gdn_slot = self.ingress.active_gdn_slot().unwrap_or(0);
        // **准入(2026-11-12)**:先问账,再选槽/拷贝。
        //
        // - `Skip` ⇒ 不占格、不选槽、不搬 159 MiB;
        // - `Replace(victim)` ⇒ 先整体释放 victim(设备槽 + 宿主/盘 + 账),
        //   再照常 capture(同一笔操作内完成,避免中间态超容);
        // - `Touch` ⇒ 同键已在账:照常重拍(内容刷新),不占新格;
        // - `Transient` / 无会话归属 / `session_cap=0` ⇒ `Add`(旧行为)。
        //
        // 快照准入策略由 store 自己的 SnapPlanCfg 持有；这里只传保护面。
        // 活跃 turn 的最新恢复点不能被同会话的 Replace 顶掉。
        let mut protect_admit: Vec<owl_store::SnapKey> = Vec::new();
        if let Ok(act) = self.ingress.active_turn() {
            if let Some((_, k)) = self.ingress.active_last_snap(act.id) {
                protect_admit.push(k);
            }
        }
        // 单会话 GPU 快照上限/总上限打满且唯一候选正好是受保护的当前尾快照时，
        // store 的 admit_snap_for_capture 会对 Durable 新边界重试无保护准入
        // （旧尾下沉/替换，Tail 必须能推进）；Transient 仍不顶掉 Durable。
        let admit = self
            .store
            .admit_snap_for_capture(sid, key, durability, &protect_admit);
        match admit {
            owl_store::protocol::SnapAdmit::Add => {
                owl_shared::metrics::with_metrics_store(|m| {
                    m.counter_add("snap.admit.add", 1, file!(), line!());
                });
            }
            owl_store::protocol::SnapAdmit::Touch => {
                owl_shared::metrics::with_metrics_store(|m| {
                    m.counter_add("snap.admit.touch", 1, file!(), line!());
                });
            }
            owl_store::protocol::SnapAdmit::Skip(reason) => {
                owl_shared::metrics::with_metrics_store(|m| {
                    m.counter_add("snap.admit.skip", 1, file!(), line!());
                });
                owl_shared::log_debug!(
                    "snap",
                    "准入跳过:session={sid:#x} key={key:?} role={role:?} reason={reason:?}"
                );
                return Ok(false);
            }
            owl_store::protocol::SnapAdmit::Replace(victim) => {
                // **Transient 捕获绝不为腾准入位下沉/丢弃 Durable**：
                // 瞬态只是 rollback 加速面，宁可跳过本次捕获。
                if durability == owl_store::protocol::SnapDurability::Transient
                    && self.store.snapshot_view(victim).durability
                        == Some(owl_store::protocol::SnapDurability::Durable)
                {
                    owl_shared::metrics::with_metrics_store(|m| {
                        m.counter_add("snap.admit.transient.skip_durable", 1, file!(), line!());
                    });
                    return Ok(false);
                }
                owl_shared::metrics::with_metrics_store(|m| {
                    m.counter_add("snap.admit.replace", 1, file!(), line!());
                });
                // Durable 必须先下沉保内容（4 槽档布局锚点不能逐空）；Transient 直接丢。
                self.displace_snap_for_admit(sid, victim).await?;
            }
        }
        let slot = match self
            .try_snap_ensure_slot(
                key,
                role == owl_store::protocol::SnapRole::Tail,
                Some(durability),
            )
            .await?
        {
            Some(slot) => slot,
            None => {
                owl_shared::log_debug!(
                    "snap",
                    "快照槽满:跳过 {role:?} 捕获 key={key:?}（保住当前 Tail）"
                );
                return Ok(false);
            }
        };
        // 两 rank 各拍各自的池(镜像分配 ⇒ slot 号同构);
        // store 的 state 账是 **host 单份** ⇒ 身份只登记一次(内容相同)。
        {
            let (dev, peer) = (&mut self.device.dev, self.device.peer.as_mut());
            crate::utils::mirror2!(dev, peer,
                d => d.snap_dev(gdn_slot, key, slot),
                p => p.snap_dev(gdn_slot, key, slot))?;
        }
        if self.boot.cfg.knobs.probes.debug {
            owl_shared::log_debug!(
                "dbg snap",
                "捕获 blocks={full_blocks} key={key:?} slot={slot} ⇒ used={}",
                self.device.snap_used()
            );
        }
        // 登记/触达(层 = 设备;档 = 调用方给的事实)
        //
        // ⚠️ 2026-10-28 定谳:必须走 `register_snap_captured`(单源),
        // 不能直接 `state.register_snap_owned` —— 同名边界快照重拍
        // (truncate 尾部重算 / 同 prompt 再次到达同一边界)会产生同键,
        // 若旧键已在宿主/盘就**留尸** ⇒ 下次下沉 `snap_host.put` 撞
        // 「已在宿主层」⇒ 整个 turn 500(实测第 3 次请求必现)。
        // **记账单元 = 一条快照的总字节**(单 rank 平面 × world;2026-11-01):
        // 与盘上文件/宿主块/下沉检查同一口径 —— 按单 rank 记会让 TP2 的
        // `plan_snap_offload` 报「账 79MB ≠ 布局 159MB」而弃置整个 turn。
        let (ghosts, disk_ghost) = {
            let snap_bytes = self.store.store_facts()?.snap_file_bytes;
            self.store.register_snap_captured(
                key,
                snap_bytes,
                durability,
                sid,
                full_blocks,
                role,
            )?
        };
        if let Some(path) = disk_ghost {
            // 同键重拍：旧盘文件已出账，但文件必须删；否则盘上留尸。
            self.pending_unlinks.enqueue(path);
        }
        if ghosts > 0 {
            owl_shared::metrics::with_metrics_store(|m| {
                m.counter_add(
                    "store.snap.rebind_ghost_dropped",
                    ghosts as u64,
                    file!(),
                    line!(),
                );
            });
        }
        // **P1-2 / A3**:本 turn 的最新边界进入显式硬 pin。
        // capture 成功后替换旧 pin：先 pin 新键，再释放旧键。
        let at = full_blocks.saturating_mul(self.device.page());
        let turn_id = self.ingress.active_turn()?.id;
        let old_snap = self
            .ingress
            .active_last_snap(turn_id)
            .map(|(_, key)| key);
        self.replace_turn_snap(turn_id, old_snap, Some(key))?;
        if !self.ingress.note_active_last_snap(turn_id, key, at) {
            return Err(ModelError::EngineInvariant {
                what: format!("capture: 活跃 turn {turn_id} 不在账"),
            });
        }
        Ok(true)
    }

    /// **在游标当前链尾补拍一张快照**(2026-11-03:客户端中断长 prefill 时用)。
    ///
    /// 为什么需要:正常路径每个边界都会 `capture_gdn_snap_tail`(它**幂等** ——
    /// 同一 fed 不重复拍),而**是否真拍**由 `snap_keep` 节奏决定;本档(非虚拟化)
    /// 的节奏 = `last_boundary || 每 SNAP_EVERY 个边界 || 消息边界`。客户端在
    /// prefill **中段**断开时,既没有"末边界"也不一定撞上锚点 ⇒ 链虽然发布了
    /// (中断落账),但**边界上没有快照** ⇒ `reuse_face` 只能退回 1 块
    /// (实测 `matched=769 m_raw=1`)⇒ 中断前算完的几万 token 下一轮白重算。
    ///
    /// 这里强制在**当前链尾**重拍一张(`Durable`:prompt 段值得下沉宿主)——
    /// 花 ~31 ms 换回"已算完的前缀可复用"。
    pub(crate) async fn capture_snap_at_cursor(
        &mut self,
        sid: u64,
        durability: owl_store::protocol::SnapDurability,
        role: owl_store::protocol::SnapRole,
    ) -> Result<bool> {
        let (full_blocks, key) = {
            let (blocks, tail) = self
                .store
                .session_chain_cursor(sid)
                .map_err(|_| ModelError::Msg(format!("会话 {sid} 不在账")))?;
            (blocks, owl_store::SnapKey::at_boundary(tail))
        };
        if full_blocks == 0 {
            return Ok(false);
        }
        // **键与 GDN 态必须同一边界**（2026-11-26）。
        //
        // 正常路径由页边界事件推进链游标；spec 满接受轮旧代码不拍边界，
        // 于是 `chain.blocks()` 可能落后于 `act.fed`。此时当前 GDN 态是
        // state@fed，把它存到 state@(blocks*page) 的键上 = 下一轮复原错状态
        // （实测输出跑偏）。宁可少一张尾快照，也不许静默错值。
        if let Ok(act) = self.ingress.active_turn() {
            let fed = act.fed;
            let at = full_blocks * self.device.page1();
            if at != fed {
                owl_shared::log_debug!(
                    "snap",
                    "cursor 补拍跳过:session={sid:#x} 链边界 {at} ≠ fed {fed}"
                );
                return Ok(false);
            }
        }
        let captured = self
            .capture_snap_at_boundary(sid, key, full_blocks, durability, role)
            .await?;
        if captured {
            // **L1 键回填**:cursor 边界若正好是某个消息边界,记下 key
            // （turn 末 Dense 尾锚点通常在最后一个消息边界之后，不匹配 = 正常）。
            let page = self.device.page1();
            let at = full_blocks * page;
            if let Some(turn_id) = self.ingress.active_turn().ok().map(|a| a.id) {
                if !self.ingress.note_active_snap_key(turn_id, at, key) {
                    return Err(ModelError::EngineInvariant {
                        what: format!("cursor 补拍: 活跃 turn {turn_id} 不在账"),
                    });
                }
            }
            owl_shared::log_info!(
                "snap",
                "cursor 补拍:session={sid:#x} 边界 {full_blocks} 块 的快照已就位(role={role:?})"
            );
        }
        Ok(captured)
    }

    /// **测试专用快照选槽入口**：生产路直接走 `try_snap_ensure_slot`。
    #[cfg(test)]
    pub(crate) async fn snap_ensure_slot(&mut self, key: owl_store::SnapKey) -> Result<u32> {
        let out = self
            .store_hook(crate::mem::StoreHook::state_slot(key, false, None))
            .await?;
        out.state_slot.ok_or_else(|| ModelError::EngineInvariant {
            what: format!("Acquire(State::Slot) 未返回快照槽: {key:?}"),
        })
    }
}
