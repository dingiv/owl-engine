//! turn 启动执行半（begin）。

use super::*;

impl<D: DeviceClient> crate::running::Engine<D> {
    /// turn 启动执行(设备侧照办):GDN 格重置 / 边界快照恢复 + 持久
    /// 块表重写(write_bt;图烘焙 bt 指针,内容重写指针稳定图不重捕)
    pub(crate) async fn execute_begin(&mut self, mut b: BeginPlan) -> Result<()> {
        // schedule 里出账的死文件必须在任何盘上重挂/回灌之前删掉
        // （同名路径可能马上被复用；旧文件残留还会让盘账/物理对不上）。
        self.memory.host.flush_disk().await;
        // **上一 turn 的池缓存**(§23.9):turn 收尾之后才 free 的大额临时块
        // (`RELEASE_THRESHOLD=∞` 下不主动清就永远占着)在新 turn 起点一并回收。
        // 放在 begin 之前:此时设备已空闲,连同步一起做代价最小(ms 级)。
        let _ = self.device.trim_pools().await;
        // 性能面:本轮 epoch 起点(/debug/perf?epoch=1 = 只看本轮;不 reset,
        // 历史样本仍可全量查询 —— perf-framework.md §三)
        owl_shared::metrics::mark_epoch();
        // **删后旧身份的盘层快照收尾**(重挂 / 丢弃):必须在**任何快照恢复之前**
        // —— 新链的恢复键可能落在盘层,回灌按新键查文件。
        if let Some(ex) = b.image_exec.as_ref() {
            if !ex.snap_disk.is_empty() {
                self.memory.execute_snap_disk_ops(&ex.snap_disk).await?;
            }
        }
        // **诊断(probes.debug)**:本轮恢复点(键/层/归属/深度)与是否重置 GDN ——
        // 多图 × 删除 × 前缀复用尾查的位置帧证据(2026-10-24)。
        if self.boot.probes.debug {
            match b.restore_key {
                Some(k) => owl_shared::log_info!(
                    "vlm-dbg",
                    "restore key={:?} tier={:?} owner={:?} reset_gdn={}",
                    k,
                    self.memory.state_locate(k),
                    self.memory.bank.snap_session_info(k),
                    b.reset_gdn
                ),
                None => owl_shared::log_info!(
                    "vlm-dbg",
                    "restore 无键(reset_gdn={};prefix 命中 {} tok?)",
                    b.reset_gdn,
                    b.pending_loads.len()
                ),
            }
        }
        // 快照就位(host 侧:store 层账 + 必要时一条 swap 回灌)——
        // **必须在设备半之前**:两 rank 的快照恢复都要用就位后的槽。
        let restore_slot = if !b.reset_gdn {
            match b.restore_key {
                Some(key) => Some(self.snap_ensure_resident(key).await?),
                None => None,
            }
        } else {
            None
        };
        // **S3-3b:待回灌块**(内容在宿主层)在段边界搬到设备,并把新槽写回块表 ——
        // 必须在 `write_bt` 之前(否则写进设备的是占位坏槽)。
        // 搬运/腾槽/账目全在 `StoreHook::Acquire(Load)` 内；这里只交请求。
        if !b.pending_loads.is_empty() {
            let pending_loads = std::mem::take(&mut b.pending_loads);
            let turn = self.ingress.active_turn()?.id;
            let outcome = self
                .store_hook(crate::store_hook::StoreHook::load(
                    b.session_id,
                    turn,
                    pending_loads,
                ))
                .await?;
            owl_shared::log_debug!(
                "store",
                "段边界回灌 {} 块(session={};宿主→设备;一条命令;腾槽 {:?})",
                outcome.loaded_blocks,
                b.session_id,
                outcome.applied
            );
        }
        // **leave-gap 旧链尾引用释放**：必须在宿主回灌完成之后 —— 先 drop
        // 会把待回灌的宿主内容一并 evict。这里只 decref 缓存身份，槽真正
        // free 仍由 store/调度器决定。
        if let Some(ex) = b.image_exec.as_ref() {
            let mut released = 0usize;
            for h in &ex.release_chains {
                if self.memory.bank.drop_chain(*h)? {
                    released += 1;
                }
            }
            if released > 0 {
                owl_shared::log_debug!(
                    "img-evict",
                    "旧链尾引用释放 {released} 块(session={};宿主回灌已先完成)",
                    b.session_id
                );
            }
        }
        // **懒回灌（W3）**：起点视图必须在**第一个 chunk 之前**立 ——
        // 命中面只回灌了 sink + recent 窗,其余是占位符;`past_view_of` 在无视图时
        // 会退 dense 链（有洞则读错页）。这里放在回灌**之后**（sink/recent 已在设备）、
        // `begin_dev` 之前（后者只写设备块表,与视图无关）。
        if let Some(seed) = b.lazy_view.clone() {
            let _seeded = self.seed_turn_start_view(b.session_id, seed)?;
        }
        let table = self.memory.session(b.session_id)?.block_table.clone();
        // 设备半(两 rank **并发**推进):GDN 重置/快照恢复 + 持久块表重写
        // (并发理由同 prefill:单边先行 ⇒ 对端 AR 撞 5s 自旋)
        let (reset_gdn, restore_key, gdn_slot) = (b.reset_gdn, b.restore_key, b.gdn_slot);
        // **懒回灌( W3)**：带洞的块表不能写进设备持久块表。能跳过的前提是
        // 本档没有任何"直读持久块表"的臂(`select_partial` ⇒ 配置层已强制
        // `decode_arm = v2`;verify 走 FI/ v2 视图表)。否则响亮拒 —— 绝不
        // 写出"看似稠密"的错页。
        let write_bt = match table
            .iter()
            .position(|x| owl_store::is_host_placeholder(*x))
        {
            None => true,
            Some(i) => {
                let k = &self.boot.cfg.knobs;
                let view_only = matches!(k.env.attn.decode_arm, owl_shared::config::DecodeArm::V2)
                    && matches!(
                        k.env.attn.verify_arm,
                        owl_shared::config::VerifyArm::V2 | owl_shared::config::VerifyArm::Fi
                    );
                if !view_only {
                    return Err(ModelError::EngineInvariant {
                        what: format!(
                            "begin:块表第 {i} 项是宿主占位符,但本档存在直读持久块表的臂 \
                             (decode={:?} / verify={:?}) ⇒ 拒绝写出错页",
                            k.env.attn.decode_arm, k.env.attn.verify_arm
                        ),
                    });
                }
                owl_shared::counter_inc!("kvmem.lazy_prefix.bt_skipped");
                owl_shared::log_info!(
                    "kvmem",
                    "begin:块表含洞(首洞下标 {i} / 共 {} 项) ⇒ 跳过持久块表重写 \
                     (decode=v2 + verify 视图表;洞只由视图页表表达)",
                    table.len()
                );
                false
            }
        };
        // **草稿 ring 的沿用/清零判定**（§10.18，纯 host）：
        // 沿用 = ring 里 `[lo, cached)` 那段 token 与本轮 prompt 同一区间**逐 token
        // 相等**（上一轮收尾时留下的标签），且该行期间没被别的 turn 写过。
        // 判完把本 turn 的覆盖上界初始化成「沿用了多远」，否则从 0 起算。
        let (cached_start, text_prompt, cached_text) = {
            let a = self.ingress.active_turn()?;
            let cached_text = a
                .draft_text_prefix
                .get(a.cached_start)
                .copied()
                .ok_or_else(|| ModelError::EngineInvariant {
                    what: format!(
                        "begin: draft_text_prefix 缺 cached_start={}（prefix 长 {}）",
                        a.cached_start,
                        a.draft_text_prefix.len()
                    ),
                })?;
            if a.draft_text_ids.len() != a.prompt_ids.len() {
                owl_shared::log_info!(
                    "spec-diag",
                    "草稿文本影子:prompt={} text={} 剔除={}(图片/pad/vision 边界)",
                    a.prompt_ids.len(),
                    a.draft_text_ids.len(),
                    a.prompt_ids.len() - a.draft_text_ids.len()
                );
            }
            (a.cached_start, a.draft_text_ids.as_slice(), cached_text)
        };
        let reuse = self.memory.draft.begin(
            gdn_slot,
            text_prompt,
            cached_text,
            reset_gdn,
            self.boot.probes.step_profile,
        );
        let keep_draft_ring = reuse.is_some();
        self.device.dev.draft_cover.reset(reuse);
        if let Some(p) = self.device.peer.as_mut() {
            p.draft_cover.reset(reuse);
        }
        if self.boot.probes.step_profile {
            match reuse {
                Some((lo, upto)) => owl_shared::log_info!(
                    "spec-diag",
                    "草稿 ring 沿用:slot={gdn_slot} cached={cached_start}/text={cached_text} 覆盖=[{lo},{upto})"
                ),
                None if !reset_gdn => owl_shared::log_info!(
                    "spec-diag",
                    "草稿 ring 清零:slot={gdn_slot} cached={cached_start}/text={cached_text}(无同源标签)"
                ),
                None => {}
            }
        }
        {
            let (dev, peer) = (&mut self.device.dev, self.device.peer.as_mut());
            crate::exec::mirror2!(dev, peer,
                d => d.begin_dev(reset_gdn, restore_key, restore_slot, gdn_slot, &table, write_bt, keep_draft_ring),
                p => p.begin_dev(reset_gdn, restore_key, restore_slot, gdn_slot, &table, write_bt, keep_draft_ring))?;
        }
        // `begin_dev` 刚把共享持久块表改成**本 turn** 的链；记下归属，
        // 让 W1 decode 在换 turn 时知道要重写（并发档 prefill+decode 交织）。
        let begin_turn = self.ingress.active_turn()?.id;
        self.memory
            .host
            .set_bt_owner(write_bt.then_some(begin_turn));
        Ok(())
    }
}
