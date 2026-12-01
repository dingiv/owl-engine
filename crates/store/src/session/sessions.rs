//! 会话账子结构（`SessionStore`）。
//!
//! 所有权：`SessionTable` + `MtpStore` 都在这里。`Store` 只做组合与跨腿
//! 复合操作；engine 不能拿到 `&mut SessionStore`，只能走 `Store` 语义口。

use super::*;

/// 会话账 + MTP 草稿链的从属账房。
pub struct SessionStore {
    table: SessionTable,
    mtp: MtpStore,
}

impl SessionStore {
    /// 装配（`Store::new` 调用一次）。
    pub(crate) fn new(mtp: MtpStore) -> Self {
        Self {
            table: SessionTable::new(),
            mtp,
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

    /// MTP 增长（会话表 + MTP 腿同屋借用）。
    pub(crate) fn ensure_mtp_for_len(&mut self, sid: u64, cover: usize) -> Result<Vec<u32>> {
        let s = self.table.session_mut(sid)?;
        self.mtp.ensure_for_len(&mut s.mtp_block_table, cover)?;
        Ok(s.mtp_block_table.clone())
    }

    /// 替换 MTP 表（先还旧表，失败恢复旧表）。
    pub(crate) fn commit_mtp_table(&mut self, sid: u64, table: Vec<u32>) -> Result<()> {
        let mut old = {
            let s = self.table.session_mut(sid)?;
            std::mem::take(&mut s.mtp_block_table)
        };
        if let Err(e) = self.mtp.release_table(&mut old) {
            if let Some(s) = self.table.get_mut(sid) {
                s.mtp_block_table = old;
            }
            return Err(e.into());
        }
        self.table.session_mut(sid)?.mtp_block_table = table;
        Ok(())
    }

    /// MTP 归还。
    pub(crate) fn mtp_release_table(&mut self, table: &mut Vec<u32>) -> crate::StoreResult<()> {
        self.mtp.release_table(table)
    }

    /// MTP 空闲页（测试/诊断）。
    pub fn mtp_free_slots(&self) -> usize {
        self.mtp.free_slots()
    }
}
