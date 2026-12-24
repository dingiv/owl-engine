//! **Session 运行态账**（状态按生命周期归 engine；Store 只留 session_id 绑定的资产账）。
//!
//! Phase 1.3 起步：先接管临时会话标记（`ephemeral`）与运行态条目生命周期；
//! tokens/positions/guard/prefix planner/turn_gate 随后按同一台账迁入，避免在
//! Store 与 engine 之间复制状态。

use std::collections::HashMap;

/// 会话历史 guard 的尾部容差（token；与旧 Store 匹配同口径）。
pub(crate) const MATCH_TAIL_TOLERANCE: usize = 4;

/// 单个会话在 engine 侧的运行态（仅运行期需要，不随资产持久化）。
#[derive(Clone, Debug, Default)]
pub(crate) struct SessionRuntime {
    /// 客户端未给 session id 的临时会话：turn 终局即还草稿链（除非 prefix_cache）。
    pub(crate) ephemeral: bool,
    /// 草稿链从内容寻址缓存/旧链借来的前缀页数（0 = 自建链）。
    pub(crate) mtp_inherited_pages: usize,
    /// 位置账代数（rebase / truncate / image-gap 递增）。
    pub(crate) position_epoch: u32,
    /// 本会话是否持有一条 gapped 链（leave-gap 后；turn 内状态）。
    pub(crate) local_chain: bool,
    /// 当前最大绝对位置（三轴 max；空账 = 0）。
    pub(crate) max_pos: i32,
    /// 上一轮 prompt 段的 padded 长度（0 = 未收口）。
    pub(crate) prompt_boundary: usize,
    /// 已入 KV 的 token 原文（prompt + 生成；engine 运行态真源）。
    pub(crate) tokens: Vec<u32>,
    /// 逐 token 的 m-RoPE 绝对位置（与 tokens 等长）。
    pub(crate) positions: Vec<[i32; 3]>,
}

/// engine 持有的 session 运行态表（按 session_id 索引）。
#[derive(Clone, Debug, Default)]
pub(crate) struct SessionRuntimeStore {
    sessions: HashMap<u64, SessionRuntime>,
}

impl SessionRuntimeStore {
    /// 会话首次进入 engine 运行态时登记；已有条目只触达，不覆盖 ephemeral。
    ///
    /// `ephemeral_if_new` = 本次请求是否客户端未给 id（`submit(None)`）。
    pub(crate) fn ensure(&mut self, id: u64, ephemeral_if_new: bool) {
        self.sessions.entry(id).or_insert(SessionRuntime {
            ephemeral: ephemeral_if_new,
            mtp_inherited_pages: 0,
            position_epoch: 0,
            local_chain: false,
            max_pos: 0,
            prompt_boundary: 0,
            tokens: Vec::new(),
            positions: Vec::new(),
        });
    }

    /// 会话关闭/账清：移除运行态（幂等）。
    pub(crate) fn remove(&mut self, id: u64) {
        self.sessions.remove(&id);
    }

    /// 是否临时会话（未知 id = false；Store 资产可能由测试/盘恢复先行建立）。
    pub(crate) fn is_ephemeral(&self, id: u64) -> bool {
        self.sessions.get(&id).is_some_and(|s| s.ephemeral)
    }

    pub(crate) fn set_mtp_inherited(&mut self, id: u64, pages: usize) {
        self.sessions
            .entry(id)
            .or_insert_with(SessionRuntime::default)
            .mtp_inherited_pages = pages;
    }

    pub(crate) fn clear_mtp_inherited(&mut self, id: u64) {
        if let Some(s) = self.sessions.get_mut(&id) {
            s.mtp_inherited_pages = 0;
        }
    }

    pub(crate) fn mtp_inherited(&self, id: u64) -> usize {
        self.sessions.get(&id).map(|s| s.mtp_inherited_pages).unwrap_or(0)
    }

    pub(crate) fn bump_position_epoch(&mut self, id: u64) {
        let s = self
            .sessions
            .entry(id)
            .or_insert_with(SessionRuntime::default);
        s.position_epoch = s.position_epoch.wrapping_add(1);
    }

    #[cfg(test)]
    pub(crate) fn position_epoch(&self, id: u64) -> u32 {
        self.sessions.get(&id).map(|s| s.position_epoch).unwrap_or(0)
    }

    pub(crate) fn set_local_chain(&mut self, id: u64, on: bool) {
        self.sessions
            .entry(id)
            .or_insert_with(SessionRuntime::default)
            .local_chain = on;
    }

    pub(crate) fn clear_local_chain(&mut self, id: u64) {
        if let Some(s) = self.sessions.get_mut(&id) {
            s.local_chain = false;
        }
    }

    pub(crate) fn local_chain(&self, id: u64) -> bool {
        self.sessions.get(&id).is_some_and(|s| s.local_chain)
    }

    pub(crate) fn set_max_pos(&mut self, id: u64, max_pos: i32) {
        self.sessions
            .entry(id)
            .or_insert_with(SessionRuntime::default)
            .max_pos = max_pos;
    }

    pub(crate) fn max_pos(&self, id: u64) -> i32 {
        self.sessions.get(&id).map(|s| s.max_pos).unwrap_or(0)
    }

    pub(crate) fn set_prompt_boundary(&mut self, id: u64, boundary: usize) {
        self.sessions
            .entry(id)
            .or_insert_with(SessionRuntime::default)
            .prompt_boundary = boundary;
    }

    pub(crate) fn prompt_boundary(&self, id: u64) -> usize {
        self.sessions.get(&id).map(|s| s.prompt_boundary).unwrap_or(0)
    }

    /// 全部已知会话的 prompt_boundary（Store 身份匹配查询用）。
    pub(crate) fn prompt_boundaries(&self) -> std::collections::HashMap<u64, usize> {
        self.sessions
            .iter()
            .map(|(id, s)| (*id, s.prompt_boundary))
            .collect()
    }

    pub(crate) fn set_tokens(&mut self, id: u64, tokens: Vec<u32>) {
        self.sessions
            .entry(id)
            .or_insert_with(SessionRuntime::default)
            .tokens = tokens;
    }

    pub(crate) fn tokens(&self, id: u64) -> &[u32] {
        self.sessions
            .get(&id)
            .map(|s| s.tokens.as_slice())
            .unwrap_or(&[])
    }

    pub(crate) fn truncate_tokens(&mut self, id: u64, keep: usize) {
        if let Some(s) = self.sessions.get_mut(&id) {
            s.tokens.truncate(keep);
        }
    }

    pub(crate) fn clear_tokens(&mut self, id: u64) {
        if let Some(s) = self.sessions.get_mut(&id) {
            s.tokens.clear();
        }
    }

    /// 全部已知会话的 token 账（测试用）。
    #[cfg(test)]
    pub(crate) fn token_slices(&self) -> std::collections::HashMap<u64, &[u32]> {
        self.sessions
            .iter()
            .map(|(id, s)| (*id, s.tokens.as_slice()))
            .collect()
    }

    pub(crate) fn set_positions(&mut self, id: u64, positions: Vec<[i32; 3]>) {
        self.sessions
            .entry(id)
            .or_insert_with(SessionRuntime::default)
            .positions = positions;
    }

    pub(crate) fn positions(&self, id: u64) -> &[[i32; 3]] {
        self.sessions
            .get(&id)
            .map(|s| s.positions.as_slice())
            .unwrap_or(&[])
    }

    pub(crate) fn truncate_positions(&mut self, id: u64, keep: usize) {
        if let Some(s) = self.sessions.get_mut(&id) {
            s.positions.truncate(keep);
        }
    }

    pub(crate) fn clear_positions(&mut self, id: u64) {
        if let Some(s) = self.sessions.get_mut(&id) {
            s.positions.clear();
        }
    }

    /// 当前会话数（engine 运行态台账；session 生命周期归 engine）。
    pub(crate) fn len(&self) -> usize {
        self.sessions.len()
    }

    #[cfg(test)]
    pub(crate) fn is_empty(&self) -> bool {
        self.sessions.is_empty()
    }

    #[cfg(test)]
    pub(crate) fn contains(&self, id: u64) -> bool {
        self.sessions.contains_key(&id)
    }

    pub(crate) fn ids(&self) -> Vec<u64> {
        self.sessions.keys().copied().collect()
    }
}

/// 会话历史守卫（engine 运行态事实；语义与旧 Store guard 同口径）。
pub(crate) fn guard_matches(tokens: &[u32], prompt: &[u32], prompt_boundary: usize) -> bool {
    let boundary = prompt_boundary.min(tokens.len());
    if boundary == 0 {
        return true;
    }
    if prompt.len() < boundary {
        return false;
    }
    let n = tokens[..boundary]
        .iter()
        .zip(prompt[..boundary].iter())
        .take_while(|(a, b)| a == b)
        .count();
    n + MATCH_TAIL_TOLERANCE >= boundary
}

/// 位置账三轴最大值（空账 = 0；与旧 `AgentSession.max_pos` 同口径）。
pub(crate) fn max_pos_of(positions: &[[i32; 3]]) -> i32 {
    positions
        .iter()
        .flat_map(|p| p.iter())
        .copied()
        .max()
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ephemeral_is_recorded_only_on_create() {
        let mut st = SessionRuntimeStore::default();
        st.ensure(7, true);
        assert!(st.is_ephemeral(7), "None ⇒ 临时会话");
        st.ensure(7, false);
        assert!(st.is_ephemeral(7), "已有会话不被后续请求改写 ephemeral");
        assert!(!st.is_ephemeral(999), "未知会话默认非临时");
        st.remove(7);
        assert_eq!(st.len(), 0);
        assert!(!st.is_ephemeral(7));
    }

    #[test]
    fn position_epoch_bumps() {
        let mut st = SessionRuntimeStore::default();
        st.ensure(7, false);
        assert_eq!(st.position_epoch(7), 0);
        st.bump_position_epoch(7);
        st.bump_position_epoch(7);
        assert_eq!(st.position_epoch(7), 2);
        assert!(!st.local_chain(7));
        st.set_local_chain(7, true);
        assert!(st.local_chain(7));
        st.clear_local_chain(7);
        assert!(!st.local_chain(7));
        st.set_max_pos(7, 123);
        assert_eq!(st.max_pos(7), 123);
        assert_eq!(max_pos_of(&[[1, 2, 3], [4, 5, 6]]), 6);
        assert_eq!(max_pos_of(&[]), 0);
        st.set_prompt_boundary(7, 42);
        assert_eq!(st.prompt_boundary(7), 42);
        assert_eq!(st.prompt_boundaries().get(&7), Some(&42));
        st.set_positions(7, vec![[0, 0, 0], [1, 1, 1], [2, 2, 2]]);
        assert_eq!(st.positions(7).len(), 3);
        st.truncate_positions(7, 2);
        assert_eq!(st.positions(7), &[[0, 0, 0], [1, 1, 1]]);
        st.clear_positions(7);
        assert!(st.positions(7).is_empty());
        st.set_tokens(7, vec![1, 2, 3]);
        assert_eq!(st.tokens(7), &[1, 2, 3]);
        assert_eq!(st.token_slices().get(&7), Some(&[1u32, 2, 3].as_slice()));
        st.truncate_tokens(7, 2);
        assert_eq!(st.tokens(7), &[1, 2]);
        st.clear_tokens(7);
        assert!(st.tokens(7).is_empty());
    }

    #[test]
    fn guard_checks_prompt_boundary_with_tail_tolerance() {
        let prompt: Vec<u32> = (0..64).collect();
        let mut tokens = prompt.clone();
        tokens.extend([900, 901, 902]);
        assert!(guard_matches(&tokens, &prompt, 64));
        let mut next = prompt.clone();
        next.extend([77, 78, 79]);
        assert!(guard_matches(&tokens, &next, 64));
        let mut tail_diff = prompt.clone();
        tail_diff[63] = 777;
        assert!(guard_matches(&tokens, &tail_diff, 64));
        let mut bad = next.clone();
        bad[10] = 999;
        assert!(!guard_matches(&tokens, &bad, 64));
        assert!(!guard_matches(&tokens, &prompt[..32], 64));
        assert!(guard_matches(&tokens, &bad, 0));
    }
}
