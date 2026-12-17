//! 会话账子结构（`SessionStore`）。
//!
//! 所有权：`SessionTable` + MTP 草稿链块账房（`KvBlockStore` + ring 开关）都在这里。

use super::*;

/// 草稿链内容寻址条目：`pages[i]` 覆盖第 `i` 个 token 页，`hashes[i]` 是它的
/// 内容身份（与 target 前缀缓存同一套 `ChainHash`）。
struct MtpChainEntry {
    hashes: Vec<crate::ChainHash>,
    pages: Vec<u32>,
}

/// 会话账 + MTP 草稿链的从属账房。
pub struct SessionStore {
    table: SessionTable,
    /// MTP 草稿链的独立块账房；ring 档 slots=0，只维护映射表。
    mtp_blocks: KvBlockStore,
    /// true = 物理环（表由 ring 映射维护，不向块账房领页/归还页）。
    mtp_ring: bool,
    /// **草稿链的内容寻址复用**（2026-12-11）：最近一条"已写到某个页边界"的
    /// 草稿链页表，键 = 该边界的**页尾 ChainHash**（与 target 前缀缓存同一套
    /// 内容身份）。
    ///
    /// 为什么只留**一条**：草稿链页池只有一份满 ctx 的量（`mtp_pages = nb`），
    /// 留多条直接吃干池子；而"下一个请求就是同一段前缀的追问"是唯一的真实
    /// 场景（实测 235k 追问必须 2×7360 页才跑得动，原因就是每个新会话都重建
    /// 整条链）。
    ///
    /// **所有权**：条目**持有**这些页各一份引用（登记时 `incref`）。被替换 /
    /// 丢弃 ⇒ 归还引用；被 `mtp_chain_take` 领走 ⇒ **所有权转移**给新会话
    /// （不再 incref，否则页数翻倍）。因此"写链的会话 + 缓存"共享同一批物理页。
    ///
    /// **为什么连带存整条 hash 链**（2026-12-11）：追问命中的前缀长度是
    /// "填窗请求的 prompt 页数"，而条目登记时链已经随生成往后长过好几页 ——
    /// 只存"最后一个边界"的 hash 会**永远差几页**而失配。存下 hash 链就能
    /// 按 `hashes[m-1]` 对齐任意 m ≤ 条目长度。
    mtp_chain: Option<MtpChainEntry>,
    /// `[spec] mtp_chain_reuse`（false = 不登记也不借，退回"每会话重建整条链"）
    mtp_reuse: bool,
}

impl SessionStore {
    /// 装配（`Store::new` 调用一次）。
    pub(crate) fn new(mtp_blocks: KvBlockStore, mtp_ring: bool, mtp_reuse: bool) -> Self {
        Self {
            table: SessionTable::new(),
            mtp_blocks,
            mtp_ring,
            mtp_reuse,
            mtp_chain: None,
        }
    }

    /// 只读：按 id 取会话账。
    pub fn session(&self, id: u64) -> Result<&AgentSession> {
        self.table.session(id)
    }

    /// `Option` 形态读取。
    pub fn session_opt(&self, id: u64) -> Option<&AgentSession> {
        self.table.get(id)
    }

    /// 可变会话账（仅 crate 内语义口使用）。
    pub(crate) fn session_mut(&mut self, id: u64) -> Result<&mut AgentSession> {
        self.table.session_mut(id)
    }

    /// 取会话（消费式；重开/重建）。
    pub(crate) fn take(&mut self, id: u64) -> Result<AgentSession> {
        self.table.take(id)
    }

    /// 放回会话。
    pub(crate) fn put(&mut self, session: AgentSession) -> Result<()> {
        self.table.put(session)
    }

    /// 取或建会话。
    pub fn get_or_create(&mut self, id: Option<u64>) -> Result<(u64, &mut AgentSession)> {
        self.table.get_or_create(id)
    }

    /// 只读取会话（诊断/匹配）。
    pub fn get(&self, id: u64) -> Option<&AgentSession> {
        self.table.get(id)
    }

    /// 可变取会话（仅 crate 内复合口）。
    pub(crate) fn get_mut(&mut self, id: u64) -> Option<&mut AgentSession> {
        self.table.get_mut(id)
    }

    /// 关闭会话账。
    pub fn close(&mut self, id: u64) -> Result<()> {
        self.table.close(id)
    }

    /// 会话迭代（只读）。
    pub fn iter(&self) -> impl Iterator<Item = &AgentSession> {
        self.table.iter()
    }

    /// 会话数。
    pub fn len(&self) -> usize {
        self.table.len()
    }

    /// 是否为空。
    pub fn is_empty(&self) -> bool {
        self.table.is_empty()
    }

    /// LRU 候选（排除 busy）。
    pub fn lru_victim_excluding(&self, busy: &std::collections::HashSet<u64>) -> Option<u64> {
        self.table.lru_victim_excluding(busy)
    }

    /// 最近会话整链（Idle 保护面）。
    pub fn recent_session_chain(&self) -> Vec<crate::ChainHash> {
        self.table.recent_session_chain()
    }

    /// 最近 Tail 快照。
    pub fn latest_tail_snap(&self) -> Option<crate::SnapKey> {
        self.table.latest_tail_snap()
    }

    /// 最近持久快照。
    pub fn latest_persistent_snap(&self) -> Option<crate::SnapKey> {
        self.table.latest_persistent_snap()
    }

    /// 指定会话的持久快照边界。
    pub fn persistent_snap_at(&self, id: u64) -> Option<(usize, crate::SnapKey)> {
        self.table.persistent_snap_at(id)
    }

    /// 指定会话最后一个可复用快照边界（过期锚点；取 msg_snap/Tail 更新者）。
    pub fn latest_reusable_snap_at(&self, id: u64) -> Option<(usize, crate::SnapKey)> {
        self.session(id).ok()?.latest_reusable_snap_at()
    }

    /// 会话前缀匹配（只读）。
    pub fn match_prefix(
        &self,
        prompt: &[u32],
        min_tokens: usize,
        busy: &std::collections::HashSet<u64>,
    ) -> Option<(u64, usize)> {
        self.table.match_prefix(prompt, min_tokens, busy)
    }

    /// 图像内容变化时的会话身份（文本投影）。
    pub fn match_prefix_text_only(
        &self,
        prompt: &[u32],
        min_tokens: usize,
        busy: &std::collections::HashSet<u64>,
    ) -> Option<(u64, usize)> {
        self.table.match_prefix_text_only(prompt, min_tokens, busy)
    }

    /// 会话资产投影。
    pub fn assets(&self) -> Vec<crate::SessionAssets> {
        self.table.assets()
    }

    /// MTP 增长（会话表 + MTP 块账房同屋借用）。
    ///
    /// 增长成功即把"当前已写满的页边界"登记进内容寻址复用面（键 = 该边界
    /// 的页尾 hash）。`Exhausted` 时**先丢缓存条目再重试一次**：缓存里那条
    /// 是上一次链的引用，它在池里挡着就永远长不出来（自愈，不需要外部
    /// 知道"什么时候该丢"）。
    pub fn ensure_mtp_for_len(&mut self, sid: u64, cover: usize) -> Result<Vec<u32>> {
        let mut dropped = false;
        loop {
            let r = {
                let s = self.table.session_mut(sid)?;
                self.mtp_blocks.ensure_for_len(&mut s.mtp_block_table, cover)
            };
            match r {
                Ok(()) => break,
                Err(e) => {
                    if dropped || self.mtp_chain.is_none() {
                        return Err(e.into());
                    }
                    dropped = true;
                    self.mtp_chain_drop()?;
                    owl_shared::log_debug!(
                        "store",
                        "mtp 链增长不足 ⇒ 先丢内容寻址缓存条目再重试（{e}）"
                    );
                }
            }
        }
        let (table, note) = {
            let s = self.table.session(sid)?;
            // 登记面：链表与已 hash 的页取小 —— 只有**完整 token 页**才有内容身份。
            let k = s.mtp_block_table.len().min(s.block_hashes.len());
            let note = (k > 0).then(|| MtpChainEntry {
                hashes: s.block_hashes[..k].to_vec(),
                pages: s.mtp_block_table[..k].to_vec(),
            });
            (s.mtp_block_table.clone(), note)
        };
        if self.mtp_reuse {
            if let Some(entry) = note {
            // 幂等门：链在 decode 里每轮都在长（cover = pos+drafts），但**已
            // hash 的页数**只在每 32 token 变一次 ⇒ 用 hash 链长度当指纹，
            // 避免每轮重建条目（重建 = 7k 次 incref/decref + 一份 60KB 拷贝）。
            let same = self
                .mtp_chain
                .as_ref()
                .map(|e| e.hashes.len() == entry.hashes.len())
                .unwrap_or(false);
            if !same {
                self.mtp_chain_drop()?;
                match self.mtp_incref_pages(&entry.pages) {
                    Ok(()) => self.mtp_chain = Some(entry),
                    Err(e) => {
                        // 登记面失败 = 页已不在（并发释放）；不登记即可，
                        // 下次增长会再来一次。**不许**把失败吞成"链没了"。
                        owl_shared::log_debug!("store", "mtp 链登记跳过（{e}）");
                    }
                }
            }
            }
        }
        Ok(table)
    }

    /// **领走**内容寻址缓存里与 `key` 对齐的前 `m` 页（所有权转移）。
    ///
    /// 未命中时**丢弃条目**：缓存只服务"同一段前缀的下一发"，别的 key 进来
    /// = 这一条再也用不上，留着只会占池。
    pub(crate) fn mtp_chain_take(
        &mut self,
        tail: crate::ChainHash,
        m: usize,
    ) -> Result<Option<Vec<u32>>> {
        if !self.mtp_reuse {
            return Ok(None);
        }
        // 命中判据 = **第 m 页的内容身份**（不是"最后一个边界"）：追问命中的
        // 前缀长度是填窗请求的 prompt 页数，条目已随生成往后长过好几页。
        let hit = self
            .mtp_chain
            .as_ref()
            .is_some_and(|e| e.pages.len() >= m && e.hashes.get(m - 1) == Some(&tail));
        if !hit {
            self.mtp_chain_drop()?;
            return Ok(None);
        }
        let Some(entry) = self.mtp_chain.take() else {
            return Ok(None);
        };
        // 归多余页的引用（`[m..]` 这份缓存自己不会再用了）。
        for &p in &entry.pages[m..] {
            if self.mtp_blocks.slot_refs(p) > 0 {
                self.mtp_blocks.decref(p)?;
            }
        }
        Ok(Some(entry.pages[..m].to_vec()))
    }

    /// 一页加引用（同会话续写：旧表还在自己手里）。
    pub(crate) fn mtp_incref_page(&mut self, slot: u32) -> crate::StoreResult<()> {
        self.mtp_blocks.incref(slot)
    }

    /// 丢弃内容寻址条目并归还它持有的引用。
    pub(crate) fn mtp_chain_drop(&mut self) -> Result<()> {
        let Some(entry) = self.mtp_chain.take() else {
            return Ok(());
        };
        for p in entry.pages {
            if self.mtp_blocks.slot_refs(p) > 0 {
                self.mtp_blocks.decref(p)?;
            }
        }
        Ok(())
    }

    /// 批量加引用（登记面）。
    fn mtp_incref_pages(&mut self, pages: &[u32]) -> crate::StoreResult<()> {
        for &p in pages {
            self.mtp_blocks.incref(p)?;
        }
        Ok(())
    }

    /// **池不够就先放掉空闲会话的草稿链**（2026-12-11）。
    ///
    /// 草稿链是**纯派生资产**（同 token 前缀 ⇒ 同链），放掉只是下次重建；
    /// target 链/会话身份一根不动。按 `last_use` 升序（LRU）挑，跳过忙会话
    /// 与请求者自己。返回释放的页数。
    pub fn mtp_release_idle(
        &mut self,
        need_free: usize,
        busy: &std::collections::HashSet<u64>,
    ) -> Result<usize> {
        let mut freed = 0usize;
        if self.mtp_free_slots() >= need_free {
            return Ok(0);
        }
        let mut victims: Vec<(u64, u64)> = self
            .table
            .iter()
            .filter(|s| !busy.contains(&s.id) && !s.mtp_block_table.is_empty())
            .map(|s| (s.id, s.last_use))
            .collect();
        victims.sort_by_key(|(_, use_tick)| *use_tick);
        for (id, _) in victims {
            if self.mtp_free_slots() >= need_free {
                break;
            }
            let mut table = {
                let s = self.table.session_mut(id)?;
                std::mem::take(&mut s.mtp_block_table)
            };
            let n = table.len();
            self.mtp_release_table(&mut table)?;
            // 链没了 ⇒ "继承页数"事实也归零（否则 extend 会以为还借着一份）。
            if let Ok(s) = self.table.session_mut(id) {
                s.mtp_inherited_pages = 0;
            }
            freed += n;
        }
        if freed > 0 {
            owl_shared::log_info!(
                "store",
                "草稿链腾位：放掉空闲会话的链 {freed} 页（需求 {need_free}，现空闲 {}）",
                self.mtp_free_slots()
            );
        }
        Ok(freed)
    }

    /// 替换 MTP 表（先还旧表，失败恢复旧表）。
    pub fn commit_mtp_table(&mut self, sid: u64, table: Vec<u32>) -> Result<()> {
        let mut old = {
            let s = self.table.session_mut(sid)?;
            std::mem::take(&mut s.mtp_block_table)
        };
        if let Err(e) = self.mtp_release_table(&mut old) {
            if let Some(s) = self.table.get_mut(sid) {
                s.mtp_block_table = old;
            }
            return Err(e.into());
        }
        self.table.session_mut(sid)?.mtp_block_table = table;
        Ok(())
    }

    /// MTP 归还：ring 档只清表；线性档归还块账房页。
    pub(crate) fn mtp_release_table(&mut self, table: &mut Vec<u32>) -> crate::StoreResult<()> {
        if self.mtp_ring {
            table.clear();
            return Ok(());
        }
        self.mtp_blocks.release_table(table)
    }

    /// MTP 空闲页（测试/诊断）。
    pub fn mtp_free_slots(&self) -> usize {
        self.mtp_blocks.report().slots_free
    }
}
