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
        // 查询语义（F8 复核）：`session(id)` 的唯一失败 = 会话不存在 ⇒ `None` 是合法答案。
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

impl Store {
    /// **boot 从盘上 ChainIndex 重建会话账**（三层缓存 C 的关键）。
    ///
    /// 盘上没有 session_id；这里用 `tail ChainHash` 派生稳定内部 id，
    /// 把 `tokens / block_hashes / prompt_boundary / last_use` 放回
    /// `SessionTable`，并给内容树登记 owner。之后请求进来
    /// `match_idle_session` 就能命中“磁盘上的 C”，admission 才能把它算成
    /// 可复用前缀，而不是 cold。
    ///
    /// `stamps` 与 `indices` 一一对应（index mtime，越大越新），用于 LRU。
    pub fn restore_disk_sessions(
        &mut self,
        indices: &[crate::disk_index::ChainIndex],
        stamps: &[u64],
    ) -> crate::StoreResult<(usize, usize)> {
        if indices.len() != stamps.len() {
            return Err(crate::StoreError::Invariant(format!(
                "boot 会话重建:索引 {} 条 ≠ stamp {} 条",
                indices.len(),
                stamps.len()
            )));
        }
        let page = self.rel.block_tokens().max(1);
        let mut restored = 0usize;
        let mut skipped = 0usize;
        let mut seen: std::collections::HashSet<crate::ChainHash> =
            std::collections::HashSet::new();
        for (idx, stamp) in indices.iter().zip(stamps) {
            if idx.block_tokens != page || idx.tokens.len() < page {
                skipped += 1;
                continue;
            }
            let mut parent = crate::ChainHash::new(0);
            let mut keys = Vec::with_capacity(idx.blocks());
            let mut ok = 0usize;
            for (bi, block) in idx.tokens.chunks(page).enumerate() {
                let tag = idx.tags.get(bi).copied().unwrap_or(0);
                parent = crate::hash_block(parent, block, tag);
                // 内容树 adopt 后的连续前缀；遇到洞即停（盘上截断语义）。
                if self.rel.carrier_of(parent).is_err() {
                    break;
                }
                keys.push(parent);
                ok += 1;
            }
            if ok == 0 {
                skipped += 1;
                continue;
            }
            let tail = keys[ok - 1];
            if !seen.insert(tail) {
                skipped += 1;
                continue;
            }
            let id = tail.raw().max(1);
            if self.sessions.get(id).is_some() {
                skipped += 1;
                continue;
            }
            let mut s = crate::AgentSession::new(id, 0);
            s.tokens = idx.tokens[..ok * page].to_vec();
            s.block_hashes = keys.clone();
            s.chain.seed(ok, tail);
            s.prompt_boundary = s.tokens.len();
            s.last_use = *stamp;
            self.sessions
                .put(s)
                .map_err(|e| crate::StoreError::Invariant(format!("boot 会话重建: {e}")))?;
            self.rel.set_chain_owner(id, &keys);
            restored += 1;
        }
        Ok((restored, skipped))
    }
}
