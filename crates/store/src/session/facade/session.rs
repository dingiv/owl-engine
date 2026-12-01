use super::super::*;

impl Store {
    /// 指定会话的全部快照键。
    pub fn session_snap_keys(&self, session: u64) -> Vec<crate::SnapKey> {
        self.rel.session_snap_keys(session)
    }

    /// 会话迭代（只读诊断）。
    pub fn sessions_iter(&self) -> impl Iterator<Item = &AgentSession> {
        self.sessions.iter()
    }

    /// 会话数（会话表上限的判据）。
    pub fn sessions_len(&self) -> usize {
        self.sessions.len()
    }

    /// 会话表是否为空。
    pub fn sessions_is_empty(&self) -> bool {
        self.sessions.is_empty()
    }

    /// LRU 候选（排除 busy 会话）。
    pub fn lru_victim_excluding(&self, busy: &std::collections::HashSet<u64>) -> Option<u64> {
        self.sessions.lru_victim_excluding(busy)
    }

    /// 最近会话链（Idle 保护面）。
    pub fn recent_session_chain(&self) -> Vec<crate::ChainHash> {
        self.sessions.recent_session_chain()
    }

    /// 最近 Tail 快照。
    pub fn latest_tail_snap(&self) -> Option<crate::SnapKey> {
        self.sessions.latest_tail_snap()
    }

    /// 最近持久快照。
    pub fn latest_persistent_snap(&self) -> Option<crate::SnapKey> {
        self.sessions.latest_persistent_snap()
    }

    /// 指定会话的持久快照边界。
    pub fn persistent_snap_at(&self, id: u64) -> Option<(usize, crate::SnapKey)> {
        self.sessions.persistent_snap_at(id)
    }

    /// 指定会话最后一个**可复用**快照边界（过期锚点；取 msg_snap/Tail 更新者）。
    pub fn latest_reusable_snap_at(&self, id: u64) -> Option<(usize, crate::SnapKey)> {
        self.sessions.session(id).ok()?.latest_reusable_snap_at()
    }

    /// 会话前缀匹配（只读）。
    pub fn match_session_prefix(
        &self,
        prompt: &[u32],
        min_tokens: usize,
        busy: &std::collections::HashSet<u64>,
    ) -> Option<(u64, usize)> {
        self.sessions.match_prefix(prompt, min_tokens, busy)
    }

    /// 图像内容变化时的会话身份（比较去掉图像段后的文本投影）。
    pub fn match_session_prefix_text_only(
        &self,
        prompt: &[u32],
        min_tokens: usize,
        busy: &std::collections::HashSet<u64>,
    ) -> Option<(u64, usize)> {
        self.sessions
            .match_prefix_text_only(prompt, min_tokens, busy)
    }

    /// `/debug/vram` 的会话资产投影。
    pub fn session_assets(&self) -> Vec<crate::SessionAssets> {
        self.sessions.assets()
    }
}
