//! 选择层视图（召回预算 / 视图 / 页链）。
//!
//! 方法挂在 `Engine`；私有辅助仍在父模块。

use super::*;

impl<D: DeviceClient> crate::running::Engine<D> {
    /// 召回预算(`OWL_SELECT_BLOCKS` / `OWL_SELECT_SINK` / `OWL_SELECT_RECENT`;
    /// 缺省 64/2/4)。选择层未接入物化 ⇒ 现在只是探针参数。
    pub(in crate::exec) fn recall_budget(&self) -> (usize, usize, usize) {
        let k = &self.boot.cfg.knobs;
        (k.select_blocks, k.select_sink, k.select_recent)
    }

    /// **B-3e-2 第 3 项:prefill 的"过去视图"**(部分驻留档)。
    ///
    /// 返回 `(页链, 视图内 token 数)`;`None` = 无视图(全量链,老路径)。
    ///
    /// - 页链 = `选中块(时间序)` ++ `会话链[recall_pos/page ..= 覆盖到本 chunk 末]`;
    /// - 视图 token 数 = `选中 token + (本 chunk 末位置 + 1 − recall_pos)`;
    /// - 需要写设备表 ⇒ 顺手把 `bt_view` 重写为**本 chunk 的**表(池块,非图槽)。
    ///
    /// 为什么要它:被踢出工作集的块已下沉(会话链上是占位符)⇒ prefill 若不换表,
    /// 读到的是占位符当页号 = 静默错页。
    pub(in crate::exec) fn past_view_of(
        &mut self,
        base: usize,
        t: usize,
    ) -> Result<Option<(Vec<u32>, usize)>> {
        // **TTFT 窗口**：只裁前缀命中的追加 turn；冷 prefill 保持全量。
        if self.boot.cfg.knobs.prefill_window_tokens > 0 {
            let (cached_start, chain) = {
                let act = self.ingress.active_turn()?;
                let session = self
                    .memory
                    .bank
                    .session_opt(act.session_id)
                    .ok_or_else(|| ModelError::Msg("prefill 窗口:会话账不在场".into()))?;
                (act.cached_start, session.block_table.clone())
            };
            // 只有“前缀已覆盖至少一个窗口”的追加 turn 才裁；系统提示只命中
            // 一小段的新会话仍走全量，避免把首轮长 prompt 的正文裁掉。
            if cached_start >= self.boot.cfg.knobs.prefill_window_tokens {
                if let Some(v) = plan_prefill_window(
                    &chain,
                    self.device.page(),
                    base,
                    t,
                    self.boot.cfg.knobs.prefill_window_tokens,
                    self.boot.cfg.knobs.prefill_window_sink_tokens,
                )? {
                    owl_shared::counter_inc!("prefill.window.used");
                    return Ok(Some(v));
                }
            }
        }
        if !self.boot.cfg.knobs.select_partial {
            return Ok(None);
        }
        // 先取视图快照(视图住在 `self.telemetry.sel` 里,后续记账要可变借同一户)
        let Some(v) = self.telemetry.sel.view() else {
            return Ok(None);
        };
        let (view_pages, view_recall, view_tokens) = (v.pages.clone(), v.recall_pos, v.tokens);
        let page = self.device.page1();
        // 本步执行 turn（多活跃时 `active()` = executing，不能取 first）。
        let chain: Vec<u32> = self
            .ingress
            .turns
            .active()
            .ok()
            .and_then(|a| self.memory.session_opt(a.session_id))
            .map(|s| s.block_table.clone())
            .unwrap_or_default();
        // **P0-2 守卫(2026-10-27)**:`base < recall_pos` 时视图不覆盖本 chunk,
        // 旧实现无条件 `return None`(退回全量链)。这**只在链上无洞时才安全** ——
        // 有洞还走 dense = 拿占位符当页号 = 静默错值(不是"信息少",是"读错页")。
        //
        // 现役流程里这条路径本不该被触发:跨 turn 命中的宿主块由
        // `plan_prefix_reuse` 的 `pending_loads` + `execute_begin` **全量回灌**
        // (且 t.view 在 turn 收口 `clear_view` 清掉),同 turn 内 `base` 单调不减。
        // 但它没有守卫 ⇒ 将来任何一处改动(裁剪点、视图生命周期)都可能静静打开
        // 它。这里改成**响亮拒**(内部不变量失守不许 panic,走 Result 上抛)。
        if base < view_recall {
            let last_lb = (base + t.saturating_sub(1)) / page;
            let has_hole = chain[..=last_lb.min(chain.len().saturating_sub(1))]
                .contains(&crate::scheduler::PENDING_LOAD_PLACEHOLDER);
            if has_hole {
                owl_shared::counter_inc!("select.prefill_view.dense_with_hole");
                return Err(ModelError::EngineInvariant {
                    what: format!(
                        "prefill 过去视图:base={base} < 视图召回点 {view_recall},但链上已有洞 \
                         (已下沉块)—— 退回全量链会读到占位符当页号。\
                         这通常意味着视图生命周期或命中面裁剪与 cached_len 错位。"
                    ),
                });
            }
            owl_shared::counter_inc!("select.prefill_view.dense_ok");
            return Ok(None); // 召回点之前且链无洞:全量链安全
        }
        // 视图覆盖点必须页对齐(`past_view` 的等效偏移算式按页推)
        if !(base - view_recall).is_multiple_of(page) {
            owl_shared::counter_inc!("select.prefill_view.unaligned_base");
        }
        // **视图门槛**:旧行为 = 只在链上真出现洞(已下沉)时才换表 ⇒ 池内
        // (≤47.7k)prefill 跟着**全量链**走,注意力 O(ctx);而 decode 读的是
        // **选中集**。两套口径同时存在。
        //
        // 2026-10-27:改成 prefill 与 decode 同源 —— 只要选择层有视图就换表。
        // 代价 = 过去只读选中块(§2.5 的质量门另验);收益 = attention 从
        // ∝ctx 变成 ∝工作集(64k 实测 16.3k→11.4k 页可见)。
        let last_lb = (base + t.saturating_sub(1)) / page;
        let has_hole = chain[..=last_lb.min(chain.len().saturating_sub(1))]
            .contains(&crate::scheduler::PENDING_LOAD_PLACEHOLDER);
        // **口径档**(`kvmem.prefill_view`;2026-10-27):
        //   on-hole(缺省)= 旧行为,无洞走全量链(更保真,attention ∝ ctx);
        //   always      = prefill 与 decode 同源视图(attention ∝ 工作集)。
        // 是语义变更 ⇒ 必须显式在配置里选,缺省不偷改。
        if !has_hole {
            if self.boot.cfg.knobs.prefill_view != PrefillViewMode::Always {
                return Ok(None);
            }
            owl_shared::counter_inc!("select.prefill_view.no_hole");
        }
        // 响亮提示(2026-10-27 实测):`always` 让 prefill 只读 top-k 选中块 ——
        // **长 system / tools schema 里未被选中的部分模型看不见** ⇒ 输出退化到
        // 1~2 token 就 EOS(复现:60k system 时 output=1;同上下文 on-hole 正常 176)。
        // 不阻断(纯长文档场景仍可用),但每次装配/每 turn 首次走这条就点名。
        if self.boot.cfg.knobs.prefill_view == PrefillViewMode::Always {
            owl_shared::counter_inc!("select.prefill_view.always_used");
        }
        self.telemetry.sel.note_prefill_subset();
        let mut pages = view_pages;
        let last = base + t.saturating_sub(1);
        // **尾部拼接的洞计数**(2026-10-27 立案):这段 = [上次召回点, 本 chunk 末),
        // 而 reconcile 的 keep 只有 sink(2 块)+recent(4 块)+top-k —— 一个 chunk
        // 有 `chunk/page` 页(2048 tok ⇒ 64 页)⇒ **只有 4 页受保护**。
        // 若其余被沉,这里 push 到的就是占位符(不是物理页号)⇒ 喂给 FI/v2 =
        // 静默错页。**先只计数不改变行为**,用实测决定是"过滤"还是"recent 扩容"。
        let mut tail_holes = 0usize;
        for lb in (view_recall / page)..=(last / page) {
            if let Some(p) = chain.get(lb) {
                if *p == crate::scheduler::PENDING_LOAD_PLACEHOLDER {
                    tail_holes += 1;
                }
                pages.push(*p);
            }
        }
        if tail_holes > 0 {
            owl_shared::counter_inc!("select.prefill_view.tail_holes");
        }
        // **视图等效偏移**(= 本 chunk **起点**处的可见 token 数)。
        //
        // 语义:换表后的链 = [召回点的选中块(时间序)] ++ [recall_pos, base+t) 的尾页 ⇒
        // 第 i 行(本 chunk 内偏移 i)的可见数 = `本值 + i + 1`。
        // ⚠️ 旧实现用的是 `last+1−recall_pos`(= **含本 chunk** 的计数)⇒
        //   `lens` 被抬高 `t`(同一 chunk 的**未来 token 泄漏**)且 choke 了 FI 表的
        //   "等效偏移"契约(见下 `fi_tables_view` 调用)⇒ 注意力窗口 = 全 ctx
        //   ⇒ **每 chunk O(ctx)**(2026-10-19 262k 冲刺实测:前向 517→1718ms/chunk)。
        let tokens = view_tokens + base.saturating_sub(view_recall);
        Ok(Some((pages, tokens)))
    }

    /// **turn 起点的合成视图（懒回灌, W3）** —— 在第一个 prefill chunk **之前**
    /// 立一个「sink 块 ++ 稠密尾窗」视图。
    ///
    /// 为什么必须在 chunk 之前：命中面现在是**稀疏**的（只有 sink + recent 窗
    /// 回灌进设备，其余是 `PENDING_LOAD_PLACEHOLDER`）。`past_view_of` 在
    /// “无视图”时退回**全量链**（dense）；有洞时那条路会把占位符当页号读。
    /// 它自己有一道响亮拒的门（`dense_with_hole`），但拒 = 本 turn 500 ——
    /// 所以正确体位是在 begin 就立视图，让 prefill / decode 都走视图页表。
    ///
    /// 视图语义与 `view_pages_at` **逐字同源**：
    /// `pages = sink 块` ++ `链[recall_pos..=pos]`，`len = sink_tokens + (pos+1 − recall_pos)`。
    /// 这里只把 `sink` 段与 `recall_pos` 定下来；尾部由 `past_view_of` 每次拼
    /// （它天然是本轮刚写的、必驻留的）。
    ///
    /// 返回 `Ok(true)` = 已立视图；`Ok(false)` = 本 turn 不需要（无洞 / 未开部分驻留）。
    /// **任何“该在场却不在场”的情形一律 `Err`**（不静默降级成全量回灌）。
    pub(in crate::exec) fn seed_turn_start_view(
        &mut self,
        sid: u64,
        seed: crate::scheduler::LazySeed,
    ) -> Result<bool> {
        if !self.boot.cfg.knobs.select_partial {
            return Ok(false);
        }
        let page = self.device.page1();
        let s = self
            .memory
            .bank
            .session_opt(sid)
            .ok_or_else(|| ModelError::Msg(format!("懒回灌视图:会话 {sid:#x} 不在账")))?;
        let chain = &s.block_table;
        let n_blocks = (seed.cached_len / page).min(chain.len());
        if n_blocks == 0 || !chain[..n_blocks].contains(&crate::scheduler::PENDING_LOAD_PLACEHOLDER)
        {
            return Ok(false); // 链上无洞 ⇒ dense 安全,不需要合成视图
        }
        // 召回点 = cached_len − recent_tokens（页对齐;`seed` 构造时已保证）
        let recent_len = seed.recent_tokens.min(seed.cached_len);
        let recall_pos = seed.cached_len - recent_len;
        if !recent_len.is_multiple_of(page) || !recall_pos.is_multiple_of(page) {
            return Err(ModelError::EngineInvariant {
                what: format!(
                    "懒回灌视图:recent {recent_len} / recall {recall_pos} 不是页 {page} 的整数倍"
                ),
            });
        }
        // **驻留校验（守卫）**:sink 段与 recent 窗必须已在设备 ——
        // 它们是 `plan_prefix_reuse` 的 `pending_loads` 清单，同一份算式。
        // 不在这里“顺手回灌”:那会把决策面（调度）与执行面（搬运）混到
        // 一个函数里，也会在回灌失败时留下半态。
        let sink_n = seed.sink_blocks.min(n_blocks);
        let recent_lo_block = recall_pos / page;
        let mut pages: Vec<u32> = Vec::with_capacity(sink_n + n_blocks - recent_lo_block);
        let mut missing: Vec<usize> = Vec::new();
        for (i, b) in chain[..sink_n].iter().enumerate() {
            if *b == crate::scheduler::PENDING_LOAD_PLACEHOLDER {
                missing.push(i);
            } else {
                pages.push(*b);
            }
        }
        for (i, b) in chain[recent_lo_block..n_blocks].iter().enumerate() {
            if *b == crate::scheduler::PENDING_LOAD_PLACEHOLDER {
                missing.push(recent_lo_block + i);
            } else {
                pages.push(*b);
            }
        }
        if !missing.is_empty() {
            return Err(ModelError::EngineInvariant {
                what: format!(
                    "懒回灌视图:sink/recent 窗里有 {} 块不在设备(sink {sink_n} 块 · recent 窗 \
                     块 [{recent_lo_block},{n_blocks}) ⇒ 首个缺位下标 {})",
                    missing.len(),
                    missing[0]
                ),
            });
        }
        if seed.blocks.len() != pages.len() {
            return Err(ModelError::EngineInvariant {
                what: format!(
                    "懒回灌视图:种子身份 {} 项 ≠ 驻留页 {} 项(调度面与视图口径分叉)",
                    seed.blocks.len(),
                    pages.len()
                ),
            });
        }
        self.telemetry.sel.set_view(crate::select::SelectView {
            pages,
            blocks: seed.blocks.clone(),
            // 选段只算 sink（recent 窗由 tail 拼入，不能再计一遍）
            tokens: sink_n * page,
            recall_pos,
        });
        owl_shared::log_info!(
            "kvmem",
            "懒回灌起点视图:session={sid:#x} cached={} tok · sink {} 块 · recent {} tok \
             (recall_pos={recall_pos}) ⇒ prefill/decode 都走视图页表",
            seed.cached_len,
            sink_n,
            recent_len
        );
        owl_shared::counter_inc!("kvmem.lazy_prefix.view_seeded");
        Ok(true)
    }

    /// **当前 pos 的视图快照**(纯 host;decode 与 verify 共用)。
    ///
    /// - 无视图态 / `pos < recall_pos` ⇒ `None`(走全量链);
    /// - 有视图 ⇒ `选中页 ++ 尾部页(recall_pos/page ..= pos/page)`;
    /// - `len` 是视图内 token 数(selected + 尾部)。
    ///
    /// 本函数**不截断**:容量/占位符由调用方按自己的契约校验
    /// (decode 保留旧的“截尾 + 告警”;verify 则结构化拒发)。
    pub(in crate::exec) fn select_view_at(&self, sid: u64, pos: usize) -> Option<SelectViewAt> {
        let v = self.telemetry.sel.view()?;
        if pos < v.recall_pos {
            return None;
        }
        let page = self.device.page1();
        let chain: Vec<u32> = self
            .memory
            .bank
            .session_opt(sid)
            .map(|s| s.block_table.clone())
            .unwrap_or_default();
        let (pages, len) = view_pages_at(&v.pages, v.tokens, &chain, v.recall_pos, pos, page)?;
        // **视图驻留校验**(2026-10-23):`pages` 是召回点的物理页快照;
        // 若之后被逐出/复用,这里会指到别的块。只读 carrier(不搬) —
        // 生产靠后续 pin 修,先让探针把失守点名。
        if self.boot.probes.dflash_probe {
            if v.blocks.len() != v.pages.len() {
                owl_shared::log_error!(
                    "view-diag",
                    "视图块/页长度不符:blocks={} pages={}",
                    v.blocks.len(),
                    v.pages.len()
                );
            } else {
                for (b, &pg) in v.blocks.iter().zip(v.pages.iter()) {
                    match self.memory.bank.carrier_of(*b) {
                        Ok(owl_store::Carrier::Device(slot)) if slot == pg => {}
                        Ok(owl_store::Carrier::Device(slot)) => owl_shared::log_error!(
                            "view-diag",
                            "视图页失守:block={b:?} 视图页={pg} 现槽={slot} pos={pos}"
                        ),
                        Ok(c) => owl_shared::log_error!(
                            "view-diag",
                            "视图页不在设备:block={b:?} 视图页={pg} carrier={c:?} pos={pos}"
                        ),
                        Err(e) => owl_shared::log_error!(
                            "view-diag",
                            "视图页 carrier 查询失败:block={b:?} 视图页={pg} pos={pos}: {e}"
                        ),
                    }
                }
            }
        }
        Some(SelectViewAt { pages, len })
    }

    /// **B-3d 每步视图展开**:`(sel_pt, sel_len)` 两个输入槽的值。
    ///
    /// - 无视图态(召回点未发生 / 已收口)⇒ **全量链 + `pos+1`**(与不开视图
    ///   逐字等价 —— 单一路径,不用切换图);
    /// - 有视图态 ⇒ `选中页 ++ 尾部页(recall_pos..=pos)` 与
    ///   `选中 token + (pos+1 − recall_pos)`;尾部页取自会话真链(连续);
    /// - 超容量(视图页数 > 池页数)= **响亮拒前的兜底**:截尾并记一次(不静默
    ///   少块 —— 选择层的账必须响)。
    pub(in crate::exec) fn select_view_step(&mut self, sid: u64, pos: usize) -> (Vec<f32>, usize) {
        let nb = self.device.pool_nb();
        let chain: Vec<u32> = self
            .memory
            .bank
            .session_opt(sid)
            .map(|s| s.block_table.clone())
            .unwrap_or_default();
        let Some(v) = self.select_view_at(sid, pos) else {
            // **占位符守卫**(B-3e-2):部分驻留档下"无视图"是致命的 —— 会话链里
            // 有 `PENDING_LOAD_PLACEHOLDER`(u32::MAX),当页号读 = 静默错页。
            // 响亮打出哨兵(调用方看日志即知:召回点没跑 / 视图被清)。
            if chain.contains(&crate::scheduler::PENDING_LOAD_PLACEHOLDER) {
                owl_shared::log_error!(
                    "cov-probe",
                    "视图缺位但会话链含占位块({} 项)⇒ 本步页表不可信(部分驻留档必须每步有视图)",
                    chain.len()
                );
            }
            self.telemetry.sel.note_view_fallback();
            let mut pt = vec![0.0f32; nb];
            for (i, b) in chain.iter().take(nb).enumerate() {
                pt[i] = *b as f32;
            }
            return (pt, pos + 1);
        };
        self.telemetry.sel.note_view_step();
        let mut pages = v.pages;
        let len = v.len;
        if pages.len() > nb {
            owl_shared::log_warn!(
                "cov-probe",
                "视图超容量:{}/{} 页 ⇒ 截尾(选块预算应 ≤ 池容量 − 尾部)",
                pages.len(),
                nb
            );
            pages.truncate(nb);
        }
        if self.boot.probes.dflash_probe {
            owl_shared::log_info!(
                "view-diag",
                "decode pos={} len={} pages={} first={:?} last={:?}",
                pos,
                len,
                pages.len(),
                &pages[..pages.len().min(6)],
                &pages[pages.len().saturating_sub(6)..]
            );
        }
        let mut pt = vec![0.0f32; nb];
        for (i, p) in pages.iter().enumerate() {
            pt[i] = *p as f32;
        }
        (pt, len)
    }
}
