//! **快照拍摄（Engine 跨域方法）**：边界/游标快照的准入、选槽、双 rank 镜像与登记。
//!
//! 单域状态仍归 Memory / DeviceSet / Ingress；这里只保留必须跨域协调的方法。

use super::*;

impl<D: DeviceClient> crate::running::Engine<D> {
    /// **在指定边界拍一张快照**(单一产地:正常 prefill/decode 边界与"中断补拍"
    /// 共用这一份 —— 槽位选择 / 双 rank 镜像 / 登记账簿 / 保护面全在此)。
    ///
    /// `key` = 边界块的内容身份;`full_blocks` = 该边界对应的整块数(记账口径)。
    /// 返回 `true` = 快照已在账(含同键 Touch);`false` = 准入 Skip(未拷贝)。
    pub(crate) async fn capture_snap_at_boundary(
        &mut self,
        sid: u64,
        key: owl_store::SnapKey,
        full_blocks: usize,
        durability: owl_store::SnapDurability,
        role: owl_store::SnapRole,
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
        // 快照准入只按角色优先级，不按活跃会话点名保护。
        let policy = owl_store::SnapAdmitPolicy {
            session_cap: self.boot.cfg.knobs.snap_session_cap,
            session_device_cap: self.boot.cfg.knobs.snap_session_device_cap,
        };
        // 活跃 turn 的最新恢复点不能被同会话的 Replace 顶掉。
        let mut protect_admit: Vec<owl_store::SnapKey> = Vec::new();
        if let Ok(act) = self.ingress.active_turn() {
            if let Some(k) = act.last_snap {
                protect_admit.push(k);
            }
        }
        match self
            .memory
            .bank
            .admit_snap(sid, key, durability, policy, &protect_admit)
        {
            owl_store::SnapAdmit::Add => {
                owl_shared::metrics::with_metrics_store(|m| {
                    m.counter_add("snap.admit.add", 1, file!(), line!());
                });
            }
            owl_store::SnapAdmit::Touch => {
                owl_shared::metrics::with_metrics_store(|m| {
                    m.counter_add("snap.admit.touch", 1, file!(), line!());
                });
            }
            owl_store::SnapAdmit::Skip(reason) => {
                owl_shared::metrics::with_metrics_store(|m| {
                    m.counter_add("snap.admit.skip", 1, file!(), line!());
                });
                owl_shared::log_debug!(
                    "snap",
                    "准入跳过:session={sid:#x} key={key:?} role={role:?} reason={reason:?}"
                );
                return Ok(false);
            }
            owl_store::SnapAdmit::Replace(victim) => {
                owl_shared::metrics::with_metrics_store(|m| {
                    m.counter_add("snap.admit.replace", 1, file!(), line!());
                });
                self.memory
                    .displace_snap_for_admit(&mut self.device, sid, victim)
                    .await?;
            }
        }
        let slot = match self
            .try_snap_ensure_slot(key, role == owl_store::SnapRole::Tail)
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
            crate::exec::mirror2!(dev, peer,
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
            let snap_bytes = self.memory.snap_file_bytes();
            self.memory.bank.register_snap_captured(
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
            self.memory.host.enqueue_unlink(path);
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
        let (turn_id, old_snap) = {
            let act = self.ingress.active_turn()?;
            (act.id, act.last_snap)
        };
        self.memory
            .replace_turn_snap(&mut self.device, turn_id, old_snap, Some(key))?;
        {
            let act = self.ingress.active_turn_mut()?;
            act.last_snap = Some(key);
            act.last_snap_at = Some(at);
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
        durability: owl_store::SnapDurability,
        role: owl_store::SnapRole,
    ) -> Result<bool> {
        let (full_blocks, key) = {
            let s = self
                .memory
                .bank
                .session_opt(sid)
                .ok_or_else(|| ModelError::Msg(format!("会话 {sid} 不在账")))?;
            (
                s.chain.blocks(),
                owl_store::SnapKey::at_boundary(s.chain.tail()),
            )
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
            if let Ok(act) = self.ingress.active_turn_mut() {
                if let Ok(i) = act.msg_snaps.binary_search(&at) {
                    act.msg_snap_keys[i] = Some(key);
                }
            }
            owl_shared::log_info!(
                "snap",
                "cursor 补拍:session={sid:#x} 边界 {full_blocks} 块 的快照已就位(role={role:?})"
            );
        }
        Ok(captured)
    }

    /// **为一次快照拍摄选设备槽**（Phase 3）：池满时的受害者下沉/丢弃
    /// 全部在 `StoreHook::Acquire(State::Slot)` 内完成。
    #[allow(dead_code)] // 快照准入的统一选槽入口（当前由调用方内联）
    pub(crate) async fn snap_ensure_slot(&mut self, key: owl_store::SnapKey) -> Result<u32> {
        let out = self
            .store_hook(crate::store_hook::StoreHook::state_slot(key))
            .await?;
        out.state_slot.ok_or_else(|| ModelError::EngineInvariant {
            what: format!("Acquire(State::Slot) 未返回快照槽: {key:?}"),
        })
    }
}
