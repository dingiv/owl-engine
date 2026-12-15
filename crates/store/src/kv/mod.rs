//! attention 块腿(`KvStore`)—— **槽池 + 内容身份前缀树**的组合(设计卷 §3.1)。
//!
//! 本模块是 S3 第一刀的落点:把 engine 现行**两本账**
//! (`blocks.rs::BlockManager` 的槽引用/自由队列 + `prefix_cache.rs` 的内容前缀树)
//! 合并成一个自洽对象,并把身份从**物理块号**切到**内容哈希**(`id.rs` 身份律)。
//!
//! # 为什么必须合并 + 换身份
//!
//! 1. **合并**:两本账原本各持一半真相 —— 前缀树存"内容 → 物理块号",
//!    槽池存"物理块 → 引用数";驱逐时要两边对账(engine 现版靠调用方
//!    `for id in evicted { decref(id) }` 手工配对)。合并后绑定引用由本对象自持,
//!    驱逐/登记自成平衡(S3 的 host 卸载要在同一个动作里"摘绑定 + 还槽",
//!    两本账更是必须同屋)。
//! 2. **换身份**:物理槽是可回收资源 —— 卸载(槽还给池)+ 复用后,任何
//!    以槽号为键的东西都会指向新内容。host 层(以及 GDN 快照键)必须以
//!    **内容身份**记账,否则假命中。(引擎侧现存隐患见 `id.rs` 头注。)
//!
//! # 与 engine 现版的等价承诺(HARD)
//!
//! 分配序(FIFO 复用)、驱逐序(叶 LRU + 惰性校验)、前缀匹配语义(逐块父链、
//! 指纹防碰撞、断链即停)、压力驱逐轮次(≤4 轮)全部**逐条对齐** `BlockManager` + `PrefixCache` 的现役行为 —— 接线刀的门就是"行为不变"(见卷内 §8 S3-2)。
//!
//! # 宿主承载(本刀只立形态,搬运在下一刀)
//!
//! 树条目持 `slot: Option<u32>`:`Some` = 设备上有副本;`None` = 内容在 host 层
//! (`Rel::offload_block` 之后)。匹配面对未绑定格返回 `slot = None`,
//! 上层据此在**段边界**回灌(`arch.md` 律③)。

pub mod chain;
pub mod slot;
pub mod tree;

use std::collections::{BTreeMap, BTreeSet};

use slot::SlotPool;

use crate::error::{StoreError, StoreResult};
use crate::id::ChainHash;
use crate::policy::{EvictCandidate, Leg};
use crate::tier::Tier;
use tree::PrefixTree;

pub use chain::{hash_block, tail_hash, BlockTag, ChainCursor};
pub use tree::{MatchedBlock, PrefixMatch};

/// 登记/驱逐的结果(上层据此维护跨腿台账 [`crate::tier::TierLedger`]）。
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CacheUpdate {
    /// 新进缓存(设备绑定 +1)的块身份。
    pub inserted: Vec<ChainHash>,
    /// 因容量被逐出的条目(内容身份, 设备槽 = `None` 表示它本来就在 host 层;
    /// 上层须为 host 条目丢掉宿主副本)。
    pub evicted: Vec<(ChainHash, Option<u32>)>,
    /// **重绑定后需弃置宿主副本的块**(2026-10-20):树条目在 host
    /// (`slot=None`),本次重算写回设备并重绑 ⇒ 宿主那份已成幽灵,
    /// 上层须弃置(`Rel::register_chain*` 的 `host.evict`)。
    pub host_drop: Vec<ChainHash>,
}

impl CacheUpdate {
    /// 是否无变化。
    pub fn is_empty(&self) -> bool {
        self.inserted.is_empty() && self.evicted.is_empty() && self.host_drop.is_empty()
    }
}

/// attention 块腿统计(报告面)。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KvStats {
    /// 槽总容量。
    pub slots_total: usize,
    /// 自由槽数。
    pub slots_free: usize,
    /// 缓存驻留块数(树条目)。
    pub cached_blocks: usize,
    /// 其中 `slot = None` 的块数（`KvStore` 原生；`Rel::report` 会扣除盘上-only）。
    pub host_blocks: usize,
    /// 其中盘上驻留的块数（`Rel::report` 从 DiskTier 合并；`KvStore` 原生看不到）。
    pub disk_blocks: usize,
    /// 缓存驻留字节(GPU 绑定块 × 单块字节)。
    pub gpu_bytes: usize,
    /// 命中次数(块级)。
    pub hits: u64,
    /// 未命中次数(查询级)。
    pub misses: u64,
    /// 累计被逐块数(容量驱逐)。
    pub evicted: u64,
    /// **宿主层同身份重复落地次数**(账漂指纹;真源在宿主层,报告时合并)。
    ///
    /// 判据:链哈希 = 内容身份 ⇒ 同身份重复落地本可幂等合并,但**非零就说明
    /// 有登记入口漏清了旧宿主副本**(2026-10-24 粘性毒化案)。非零 = 当案查。
    pub host_duplicate_landings: u64,
    /// **宿主副本缺失的删除次数**(幂等删除;真源在宿主层,报告时合并)。
    /// 非零 = 树账说宿主、内容已不在(上游曾丢内容/账漂;2026-10-25 案)。
    pub host_drop_missing: u64,
}

/// **前缀树只读归因**（T0/T1；`/debug/vram` 与准入拒绝文案共用）。
///
/// `evictable_leaf_bytes` = 当前就能出 Drop 票的**设备叶**字节；
/// `executable_bytes` = 按“叶→分叉点”整枝塌缩算出的**可执行上界**。
/// 两者都不含 `children > 0` 的共享前缀（共享前缀只能等子枝先走）。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TreeAccount {
    /// 树节点总数。
    pub nodes: usize,
    /// 叶节点总数（结构上可离开树的节点）。
    pub leaves: usize,
    /// 非叶节点数（`children > 0`，共享前缀/分支点）。
    pub shared_nodes: usize,
    /// 设备绑定的叶节点数。
    pub bound_leaves: usize,
    /// 设备叶且 `slot_refs == 1`（可直接 Drop）。
    pub evictable_leaves: usize,
    /// 设备叶但 `slot_refs > 1`（被会话/在飞面钉住）。
    pub pinned_leaves: usize,
    /// 可直接 Drop 的设备叶字节。
    pub evictable_leaf_bytes: usize,
    /// 整枝塌缩可执行上界字节（按叶→分叉点，去重）。
    pub executable_bytes: usize,
    /// 设备驻留的非叶字节（共享前缀面）。
    pub shared_prefix_bytes: usize,
}

/// **KV 槽引用 / 可下沉性诊断**（`/debug/vram` 只读面；2026-11-08 池毒化立案）。
///
/// 为什么单列：`KvStats` 只说“多少块”，说不清“为什么搬不动”。整链下沉的
/// 闸门 = [`KvStore::chain_down_span`]（链内**任一**设备块 `refs != 1` ⇒
/// 整条不出票）⇒ 毒化面必须按“引用数分布 + 不可下沉链的原因”单独报。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KvDiag {
    /// 全池槽的引用数直方图（下标 = refs，`[8]` = ≥8；0 = 自由槽）。
    pub refs_hist: [usize; 9],
    /// 仅**树绑定（设备驻留）**块的引用数直方图（口径同上）。
    pub bound_refs_hist: [usize; 9],
    /// 叶子链总数。
    pub chains: usize,
    /// `chain_down_span` 会判“不可下沉”的链数（= busy + all_host + missing）。
    pub chain_unavailable: usize,
    /// 至少有一块设备块 `refs != 1` 的链数（活跃/共享面）。
    pub chain_busy: usize,
    /// 整链都已在宿主（无设备槽可腾）的链数。
    pub chain_all_host: usize,
    /// 链尾不在树里/链为空（账面断链）。
    pub chain_missing: usize,
    /// 不可下沉链里 `refs != 1` 的设备块总数（毒化面大小）。
    pub stuck_blocks: usize,
    /// 其中 `refs == 0`（树说有槽、池说自由 ⇒ 漏 incref/decref）。
    pub stuck_refs0: usize,
    /// 其中 `refs >= 2`（仍被会话/别处持有）。
    pub stuck_shared: usize,
    /// **树形引用归因**（T0/T1；叶/共享前缀/可执行账）。
    pub tree: TreeAccount,
}

fn hist_idx(refs: u32) -> usize {
    (refs as usize).min(8)
}

/// attention 块腿(槽池 + 前缀树)。
pub struct KvStore {
    /// **会话归属**(链 → session id;2026-10-19 会话感知淘汰;0/缺省 = 无归属)。
    /// 共享前缀的块归**最后登记它的会话**(最近的会话更相关)。
    /// 仅作诊断/兼容；生命周期由内容树与 holder 决定。
    owners: BTreeMap<ChainHash, u64>,
    pool: SlotPool,
    tree: PrefixTree,
    block_tokens: usize,
    block_bytes: usize,
    hits: u64,
    misses: u64,
    evicted: u64,
    /// **离树但盘上还有副本**的块（孤儿盘文件；`Rel` 在安全点取走并出账）。
    disk_orphans: Vec<ChainHash>,
}

impl KvStore {
    /// 构造。`slots` = 池块容量;`block_tokens` = 逻辑块 token 数(本引擎 = 32);
    /// `block_bytes` = 单块字节(**真源在调用方** —— 见坑册 §42);
    /// `cache_cap` = 前缀缓存块数上限(0 = 关缓存,树不匹配不登记)。
    pub fn new(slots: usize, block_tokens: usize, block_bytes: usize, cache_cap: usize) -> Self {
        Self {
            owners: BTreeMap::new(),
            pool: SlotPool::new(slots),
            tree: PrefixTree::new(block_tokens, cache_cap),
            block_tokens,
            block_bytes,
            hits: 0,
            misses: 0,
            evicted: 0,
            disk_orphans: Vec::new(),
        }
    }

    /// 单块字节(报告/搬运的长度真源)。
    pub fn block_bytes(&self) -> usize {
        self.block_bytes
    }

    /// 单块 token 数。
    pub fn block_tokens(&self) -> usize {
        self.block_tokens
    }

    /// 池容量(槽数)。
    pub fn slots_total(&self) -> usize {
        self.pool.capacity()
    }

    /// 树条目数(诊断:adopt 后对账 —— 树只能**从根连续**匹配,
    /// 容量把根裁掉 = 复用面归零)。
    pub fn tree_len(&self) -> usize {
        self.tree.len()
    }

    /// 树容量上限(诊断)。
    pub fn tree_cap(&self) -> usize {
        self.tree.cap()
    }

    /// 自由槽数。
    pub fn slots_free(&self) -> usize {
        self.pool.free()
    }

    /// 缓存启用?
    pub fn cache_enabled(&self) -> bool {
        self.tree.enabled()
    }

    /// 覆盖 `target_len` token 的块表长度。
    fn blocks_for(&self, target_len: usize) -> usize {
        target_len.div_ceil(self.block_tokens)
    }

    /// 块表增长至覆盖 `target_len` token(**纯分配、只增不减、幂等**)。
    ///
    /// 池不足 ⇒ 响亮 `Exhausted`，**不再在这里逐缓存**。腾位是 engine 的
    /// `StoreHook::Acquire(Grow)` 职责；本函数只消费已预留的 free 槽。
    /// 这样正常路径没有第二套决策，`ops.ensure_evicted` 应恒为 0。
    ///
    /// 容量检查失败**不留半截块表**（调用方可安全重试）。
    pub fn ensure_for_len(&mut self, table: &mut Vec<u32>, target_len: usize) -> StoreResult<()> {
        let need = self.blocks_for(target_len);
        let delta = need.saturating_sub(table.len());
        owl_shared::log_debug!(
            "kv-move",
            "alloc-plan target={target_len} page={} need={need} table={} delta={delta} free={}",
            self.block_tokens,
            table.len(),
            self.pool.free()
        );
        if need <= table.len() {
            return Ok(());
        }
        if self.pool.free() < delta {
            return Err(StoreError::Exhausted(format!(
                "KV 块池纯分配不足:需 {need} 块,空闲 {},table={} —— \
                 Acquire(Grow) 预留不足(同步驱逐已删除；先走 store_hook 腾位，\
                 真容量不足则准入应拒)",
                self.pool.free(),
                table.len()
            )));
        }
        for _ in 0..delta {
            table.push(self.pool.acquire()?);
        }
        Ok(())
    }

    /// 归还会话整条块表(逆序减引用;共享块自然只剩减引用)。
    /// 归还会话块表(逐槽 `decref`)。
    ///
    /// **占位符跳过**(B-3e-2;2026-10-18):`slot = u32::MAX`([`crate::leg::HOST_PLACEHOLDER`])
    /// 表示"该块内容在宿主层、无设备槽"(部分驻留档的链洞)。
    /// 拿它去 `decref` = 触碰越界槽(实测踩:`槽 4294967295 越界`)——
    /// **没有设备槽就没有引用可还**,按定义跳过。
    pub fn release_table(&mut self, table: &mut Vec<u32>) -> StoreResult<()> {
        // **先全量校验，再统一减引用**：中途失败不能留下“前几槽已还、
        // 后几槽未还”的半截表（调用方会重试或丢弃表，二者都会坏账）。
        let capacity = self.pool.capacity();
        let mut seen = std::collections::BTreeSet::new();
        for &slot in table.iter().rev() {
            if crate::leg::is_host_placeholder(slot) {
                continue;
            }
            if slot as usize >= capacity {
                return Err(StoreError::Invariant(format!(
                    "归还块表:槽 {slot} 越界(共 {capacity} 槽)"
                )));
            }
            if !seen.insert(slot) {
                return Err(StoreError::Invariant(format!(
                    "归还块表:槽 {slot} 在表内重复"
                )));
            }
            if self.pool.refs(slot) == 0 {
                return Err(StoreError::Invariant(format!(
                    "归还块表:槽 {slot} 已是自由槽(重复归还)"
                )));
            }
        }
        for &slot in table.iter().rev() {
            if crate::leg::is_host_placeholder(slot) {
                continue;
            }
            self.pool.decref(slot)?;
        }
        table.clear();
        Ok(())
    }

    /// 取一个**新槽**(引用置 1;调用方即持有者)—— 回灌落位用。
    pub fn alloc_slot(&mut self) -> StoreResult<u32> {
        self.pool.acquire()
    }

    /// 查一块的**设备绑定**(搬出用):必须存在且 `slot = Some`。
    pub fn bound_slot(&self, chain: ChainHash) -> StoreResult<u32> {
        let e = self
            .tree
            .get(chain)
            .ok_or_else(|| StoreError::Unknown(format!("块 {chain:?} 不在缓存树里")))?;
        e.slot
            .ok_or_else(|| StoreError::Invariant(format!("块 {chain:?} 无设备绑定(已在 host 层)")))
    }

    /// **换出前置检查**(失败快于搬运):条目在 + 设备绑定 + 引用数 = 1(缓存独占)。
    /// 还有会话在用 = 活跃面,响亮拒(设计卷 §10.4 律⑤)。
    pub fn ensure_offloadable(&self, chain: ChainHash) -> StoreResult<u32> {
        let slot = self.bound_slot(chain)?;
        let refs = self.pool.refs(slot);
        if refs != 1 {
            return Err(StoreError::Busy(format!(
                "块 {chain:?}(槽 {slot})仍被 {refs} 个持有者引用,不可下沉(活跃面)"
            )));
        }
        Ok(slot)
    }

    /// 某槽当前引用数(驱逐前置检查用)。
    pub fn slot_refs(&self, slot: u32) -> u32 {
        self.pool.refs(slot)
    }

    /// 引用加一(前缀复用/共享)。
    pub fn incref(&mut self, slot: u32) -> StoreResult<()> {
        self.pool.incref(slot)
    }

    /// 引用减一(归零 = 槽回自由队列)。
    pub fn decref(&mut self, slot: u32) -> StoreResult<()> {
        let _ = self.pool.decref(slot)?;
        Ok(())
    }

    /// 命中查询(纯查询 + 触达;块级命中/未命中计数入账)。
    pub fn match_prefix(&mut self, tokens: &[u32]) -> PrefixMatch {
        self.match_prefix_tagged(tokens, &[])
    }

    /// 同 [`Self::match_prefix`],但带**逐块多模态指纹**(图像内容;空 = 纯文本)。
    ///
    /// 引擎侧 **必须**走本口:带图请求若不传指纹,换一张截图会与上一条判同
    /// (陈旧 KV 复用)。指纹由 `owl-engine` 的 `img_evict::block_tags` 产出。
    pub fn match_prefix_tagged(&mut self, tokens: &[u32], tags: &[BlockTag]) -> PrefixMatch {
        let m = self.tree.matched_blocks(tokens, tags);
        if m.matched_blocks > 0 {
            self.hits += m.matched_blocks as u64;
        } else {
            self.misses += 1;
        }
        m
    }

    /// **可整枝塌缩的块数**(纯读;见 [`crate::kv::tree::PrefixTree::collapsible_span`])。
    ///
    /// 计划器据此给 Drop 票定 `span`(一次塌一整条"无兄弟"的尾巴,直到分叉点)。
    pub fn collapsible_span(&self, tail: ChainHash) -> usize {
        self.tree.collapsible_span(tail)
    }

    /// **整枝塌缩**(批量过期;从 `tail` 往上,最多 `max_blocks`)。
    ///
    /// 每一步都要求:①仍是叶(有子即停,结构律不破);②槽引用 == 1(活跃会话
    /// 持有的块**不 evict** —— 停);③**不是多分支共享叶**（B5）；④条目在树。
    /// 返回**实际丢掉的块数**。
    ///
    /// 为什么必须成批:逐块命令在长枝上要 O(深度) 个调度轮(实测 8 块枝一轮只
    /// 出 1 张票);成批之后 = 一次调用(与"整链下沉/搬盘"的 `span` 语义对齐)。
    pub fn prune_branch(&mut self, tail: ChainHash, max_blocks: usize) -> StoreResult<usize> {
        let mut dropped = 0usize;
        let mut cur = Some(tail);
        while dropped < max_blocks {
            let Some(h) = cur else { break };
            let Some(e) = self.tree.get(h) else { break };
            if e.children > 0 {
                break; // 非叶(不该发生:调用方从叶起,逐一块后父才成叶)
            }
            if let Some(slot) = e.slot {
                if self.pool.refs(slot) != 1 {
                    break; // 活跃面:只逐缓存独占块
                }
            }
            let orphan = e.on_disk;
            let parent = e.parent;
            if orphan {
                self.disk_orphans.push(h);
            }
            if !self.drop_chain(h)? {
                break;
            }
            dropped += 1;
            // 下一块 = 父(逐掉它唯一的子之后,父才是叶)
            cur = match parent {
                Some(p) if self.tree.get(p).map(|x| x.children) == Some(0) => Some(p),
                _ => None,
            };
        }
        Ok(dropped)
    }

    /// **仅在叶且无活跃引用时才 Drop**（压力/Drop 口）。
    ///
    /// 非叶或槽引用 `refs != 1` = `Ok(false)`，不改变树/槽账。
    pub fn drop_leaf_unowned(&mut self, tail: ChainHash) -> StoreResult<bool> {
        let Some(e) = self.tree.get(tail) else {
            return Ok(false);
        };
        if e.children > 0 {
            return Ok(false); // 非叶：交给整枝 prune，不由单叶 Drop 孤儿化
        }
        if let Some(slot) = e.slot {
            if self.pool.refs(slot) != 1 {
                return Ok(false); // 活跃表/别处仍持有：不是无主缓存
            }
        }
        self.drop_chain(tail)
    }

    /// **整会话分支塌缩**（T4）：把归属于 `session` 的所有叶逐条 prune，
    /// 直到没有该会话的叶或 `max_blocks` 用完。
    ///
    /// 为什么不能只从 `session_tail_hash` prune 一次：前缀树是分叉的，
    /// 一个会话的多轮生成/消息边界会留下多条叶；只削当前 tail 会停在分叉点，
    /// 共享前缀（设备块）永远不变成叶 —— 真机表现 = “淘汰了 1 个会话，腾 0 页”。
    ///
    /// 每轮重新取叶是必要的：上一轮削掉兄弟枝后，父节点可能刚变成新叶；
    /// 归属按 `session_of`（最后登记会话）。遇到 `refs > 1` / 其他会话子枝
    /// 时 `prune_branch` 自然停手，不会越界。
    pub fn prune_session(
        &mut self,
        session: u64,
        max_blocks: usize,
    ) -> StoreResult<Vec<ChainHash>> {
        self.prune_session_to_depth(session, 0, max_blocks)
    }

    /// **保留锚点前缀的整会话分支塌缩**（T4 快照锚点）。
    ///
    /// `keep_blocks` = 从根起必须保留的连续块数（快照锚点 `at / page`）。
    /// 只删该会话**深度 > keep_blocks** 的叶段；即使削掉兄弟枝后父节点
    /// 变成新叶，也会在下一轮重新检查深度 —— 深度 ≤ keep 的节点绝不删除。
    ///
    /// 这正是“有持久快照的 idle 会话”与无快照整链回收的共用底座：
    /// - `keep_blocks = 0` → 整会话多叶回收（[`Self::prune_session`]）；
    /// - `keep_blocks > 0` → 只削锚点之后的尾巴/分支，保留 [0, keep) 可复用。
    pub fn prune_session_to_depth(
        &mut self,
        session: u64,
        keep_blocks: usize,
        max_blocks: usize,
    ) -> StoreResult<Vec<ChainHash>> {
        let mut remaining = max_blocks;
        let mut dropped = Vec::new();
        while remaining > 0 {
            let leaves: Vec<ChainHash> = self
                .tree
                .leaves()
                .into_iter()
                .filter(|(tail, _, _)| self.session_of(*tail) == session)
                .map(|(tail, _, _)| tail)
                .collect();
            if leaves.is_empty() {
                break;
            }
            let mut progressed = false;
            for tail in leaves {
                if remaining == 0 {
                    break;
                }
                let chain: Vec<ChainHash> = self
                    .tree
                    .chain_of(tail)
                    .into_iter()
                    .map(|b| b.chain)
                    .collect();
                // 只允许削到锚点边界；`chain.len() <= keep` 的枝整条保留。
                let max_drop = chain.len().saturating_sub(keep_blocks);
                if max_drop == 0 {
                    continue;
                }
                let span = max_drop.min(remaining);
                let n = self.prune_branch(tail, span)?;
                if n > 0 {
                    dropped.extend(chain.into_iter().rev().take(n));
                    remaining = remaining.saturating_sub(n);
                    progressed = true;
                }
            }
            if !progressed {
                break;
            }
        }
        Ok(dropped)
    }

    /// **废弃一条链身份**(前缀无感删除:原地重转之后,旧身份的 K 不再成立)。
    ///
    /// 为什么必须显式废:内容树的条目是"槽里存的就是这串 token 的 K"的承诺;
    /// 删中段后我们把后缀页的 K **原地重转**了 ⇒ 旧身份的条目已失真。若留着,
    /// 别的会话按旧 token 命中同一批槽 ⇒ 读到旋转过的 K(**静默错值**;实测
    /// 0.8B 连开两会话直接 NaN)。
    ///
    /// 语义边界:
    /// - **只掉树里的绑定引用**(`slot` 有值 ⇒ `decref`);调用方须已给这些槽
    ///   加了**自己的**会话引用,否则引用归零 = 槽被回收;
    /// - 宿主副本由 `Rel::drop_chain` 一并丢(内容已不成立);
    /// - 不碰槽内容(那是调用方的事);不在树 = `false`(幂等)。
    pub fn drop_chain(&mut self, chain: ChainHash) -> StoreResult<bool> {
        self.note_disk_orphan(chain);
        match self.tree.remove(chain) {
            Some(slot) => {
                // 树条目已离开：归属表必须同步删除，否则长驻服务里
                // `owners` 会随历史唯一块数无界增长，且 id 复用后串归属。
                self.forget_chain(chain);
                if let Some(slot) = slot {
                    self.pool.decref(slot)?;
                }
                self.evicted += 1;
                Ok(true)
            }
            None => Ok(false),
        }
    }

    /// 登记一条链的前缀(**整块才登记**;`table` = 该会话的逻辑块 → 槽)。
    ///
    /// 新进树的条目 ⇒ 缓存持一份绑定引用(`incref`);被容量逐出的条目 ⇒
    /// 释放绑定引用(`decref`)。引用配对全在本方法内自洽 —— 调用方不再手工配。
    pub fn register_chain(&mut self, tokens: &[u32], table: &[u32]) -> StoreResult<CacheUpdate> {
        self.register_chain_tagged(tokens, table, &[])
    }

    /// 同 [`Self::register_chain`],但带逐块多模态指纹(见 `match_prefix_tagged`)。
    pub fn register_chain_tagged(
        &mut self,
        tokens: &[u32],
        table: &[u32],
        tags: &[BlockTag],
    ) -> StoreResult<CacheUpdate> {
        let pool = &self.pool;
        let keep = |_h: ChainHash, slot: Option<u32>| slot.is_some_and(|s| pool.refs(s) > 1);
        let up = self.tree.insert_keep(tokens, table, tags, &keep);
        let mut out = CacheUpdate::default();
        self.apply_tree_update(up, &mut out)?;
        Ok(out)
    }

    /// **树变更 → 槽池引用账 + 宿主弃置清单**(两条登记入口共用,单一产地)。
    ///
    /// - `inserted`:新条目 ⇒ 槽池 `incref`(缓存持一份绑定);
    /// - `rebound`:同内容已入树、本次写到**新槽**(旧 `Some` = 老槽 ⇒
    ///   `decref` 旧的;旧 `None` = 旧副本在宿主 ⇒ 记 `host_drop` 由上层弃置;
    ///   新槽 `incref`)—— 不重绑会让重算出的新槽永远无树引用 ⇒ 不可沉;
    /// - `evicted`:条目离树 ⇒ 有槽 `decref`,host 条目进 `evicted` 由上层弃置。
    fn apply_tree_update(
        &mut self,
        up: crate::kv::tree::TreeUpdate,
        out: &mut CacheUpdate,
    ) -> StoreResult<()> {
        for (chain, slot) in &up.inserted {
            if let Some(slot) = slot {
                self.pool.incref(*slot)?;
            }
            out.inserted.push(*chain);
        }
        for (chain, old, new) in &up.rebound {
            self.pool.incref(*new)?;
            match old {
                Some(old) => {
                    self.pool.decref(*old)?;
                }
                None => out.host_drop.push(*chain),
            }
            out.inserted.push(*chain);
        }
        for (chain, slot) in &up.evicted {
            self.forget_chain(*chain);
            if let Some(slot) = slot {
                self.pool.decref(*slot)?;
            }
            self.evicted += 1;
            out.evicted.push((*chain, *slot));
        }
        Ok(())
    }

    /// **整链搬盘的候选**(S6.1):宿主里任意条目为锚 → 回溯链尾 → **整链都在宿主**
    /// 才出票(否则盘上只有部分块,重启重建不出从根连续的前缀)。
    ///
    /// 返回 `(链尾, 整链块数, 最老锚的 last_use)`,按最老在前。
    pub fn host_chain_candidates(&self, protect: &[ChainHash]) -> Vec<(ChainHash, usize, u64)> {
        // **锚必须是叶**(链尾):以任意宿主块为锚会退化成"根前缀"(span=1),
        // 真机定谳:那样只把根块搬盘 ⇒ 重启只能重建 1-2 块前缀。
        // 条件:叶在宿主 **且** 从根到叶的整条链都在宿主(否则盘上只有半链)。
        let mut out: Vec<(ChainHash, usize, u64)> = Vec::new();
        for (leaf, access, slot) in self.tree.leaves() {
            if slot.is_some() {
                continue; // 叶还在设备(轮一该管)
            }
            if protect.contains(&leaf) {
                continue;
            }
            let chain = self.tree.chain_of(leaf);
            if chain.iter().any(|b| b.slot.is_some()) {
                continue; // 整链必须都在宿主
            }
            // 块级保护：链上任意一块被点名 => 整链不搬盘。
            if chain.iter().any(|b| protect.contains(&b.chain)) {
                continue;
            }
            out.push((leaf, chain.len(), access));
        }
        out.sort_by_key(|(_, _, t)| *t);
        out
    }

    /// **宿主层削减候选**(宿主满、内容真丢时的次序;`plan_capacity` 轮零与
    /// `BlockLeg::host_relieve` 共用)。
    ///
    /// 两条结构律:
    /// 1. **只从叶向内削**(与 `evict_candidates` 同源):先删链尾,父块自然成为
    ///    新叶 ⇒ 一次给出同一条链上**连续**的 `limit` 个块,调用方按序删即可保持
    ///    "叶子先走"(删中间块会让上层子树变成不可达碎片);
    /// 2. **只出宿主驻留块**(设备块归下沉/驱逐的其它轮 —— 这里不做 I/O);
    ///    遇到设备块即止(再往上是活跃/下沉面),`protect` 命中即止。
    ///
    /// 链间次序 = 叶的新鲜度升序(**最冷先**);链内次序 = 链尾 → 链头
    /// (保留前缀:削掉的是末端,剩下的从头起仍可复用)。
    pub fn host_prune_candidates(&self, protect: &[ChainHash], limit: usize) -> Vec<ChainHash> {
        self.host_prune_candidates_scoped(protect, &[], limit)
    }

    /// 同 [`Self::host_prune_candidates`]，但硬排除 `active_sessions` 拥有的链
    /// （活跃会话工作集不可被宿主让位踢掉）。
    pub fn host_prune_candidates_scoped(
        &self,
        protect: &[ChainHash],
        active_sessions: &[u64],
        limit: usize,
    ) -> Vec<ChainHash> {
        if limit == 0 {
            return Vec::new();
        }
        let mut leaves: Vec<(ChainHash, u64)> = self
            .tree
            .leaves()
            .into_iter()
            .filter(|(c, _, slot)| {
                slot.is_none()
                    && !protect.contains(c)
                    && (active_sessions.is_empty()
                        || !active_sessions.contains(&self.session_of(*c)))
            })
            .map(|(c, t, _)| (c, t))
            .collect();
        leaves.sort_by_key(|(_, t)| *t);
        let mut out: Vec<ChainHash> = Vec::new();
        // 多叶共享前缀时 `chain_of` 会重复给出同一祖先；不去重会让
        // `host_relieve` 对同一块第二次 `drop_cached` ⇒ `Unknown`（A7 指纹）。
        let mut seen: BTreeSet<ChainHash> = BTreeSet::new();
        for (leaf, _) in leaves {
            if out.len() >= limit {
                break;
            }
            for b in self.tree.chain_of(leaf).into_iter().rev() {
                if out.len() >= limit {
                    break;
                }
                if b.slot.is_some()
                    || protect.contains(&b.chain)
                    || (!active_sessions.is_empty()
                        && active_sessions.contains(&self.session_of(b.chain)))
                {
                    break; // 设备块/保护段/活跃会话:再往上不属于"冷宿主面"
                }
                if seen.insert(b.chain) {
                    out.push(b.chain);
                }
            }
        }
        out
    }

    /// **宿主溢写候选（非丢弃）**：所有 `slot=None` 的树条目，不只叶。
    ///
    /// 与 [`Self::host_prune_candidates`] 的区别：后者是“真丢内容”，必须
    /// 从叶向内、遇设备块即停；溢写只是把宿主副本搬到盘，树仍可完整重建，
    /// 因此可以取链上的任意宿主块（含共享前缀）。调用方负责过滤
    /// “宿主副本确实在场”，并优先最冷。
    pub fn host_spill_candidates(&self, protect: &[ChainHash]) -> Vec<ChainHash> {
        // 链间次序必须与 `host_prune_candidates` 同源：最冷叶先走。
        // `tree.leaves()` 是哈希表迭代序，直接遍历会让溢写先抽热前缀，
        // 冷会话仍占着宿主 —— 这正是本轮要修的“溢写顺序随机”问题。
        let mut leaves = self.tree.leaves();
        leaves.sort_by_key(|(_, access, _)| *access);
        let mut seen: BTreeSet<ChainHash> = BTreeSet::new();
        let mut out = Vec::new();
        for (leaf, _, _) in leaves {
            for b in self.tree.chain_of(leaf).into_iter().rev() {
                if b.slot.is_some() || protect.contains(&b.chain) {
                    continue;
                }
                if seen.insert(b.chain) {
                    out.push(b.chain);
                }
            }
        }
        out
    }

    /// **会话归属查询**(0 = 无归属;B1 起仅诊断)。
    pub fn session_of(&self, chain: ChainHash) -> u64 {
        self.owners
            .get(&chain)
            .copied()
            .unwrap_or(crate::policy::NO_SESSION)
    }

    /// 树条目离开时同步清理归属（唯一删除口）。
    fn forget_chain(&mut self, chain: ChainHash) {
        self.owners.remove(&chain);
    }

    /// **块在链上的深度**(从根到该块的块数;1 = 根块)。
    pub fn depth_of(&self, chain: ChainHash) -> usize {
        self.tree.chain_of(chain).len()
    }

    /// **带会话归属的链登记**(2026-10-19 会话感知淘汰;turn 收口用)。
    /// 语义同 [`Self::register_chain`],额外把新入树的块记到 `session` 名下。
    pub fn register_chain_owned(
        &mut self,
        tokens: &[u32],
        table: &[u32],
        session: u64,
    ) -> StoreResult<CacheUpdate> {
        self.register_chain_owned_tagged(tokens, table, session, &[])
    }

    /// 同 [`Self::register_chain_owned`],但带逐块多模态指纹。
    pub fn register_chain_owned_tagged(
        &mut self,
        tokens: &[u32],
        table: &[u32],
        session: u64,
        tags: &[BlockTag],
    ) -> StoreResult<CacheUpdate> {
        let up = self.register_chain_tagged(tokens, table, tags)?;
        if session != crate::policy::NO_SESSION {
            self.set_owner(session, &up.inserted);
        }
        Ok(up)
    }

    /// 绑定归属(增量登记路径用:已知本次新增的块身份)。
    pub fn set_owner(&mut self, session: u64, chains: &[ChainHash]) {
        if session == crate::policy::NO_SESSION {
            return;
        }
        for c in chains {
            self.owners.insert(*c, session);
        }
    }

    /// **无设备绑定的链登记**(S6.1:启动按盘上索引重建树)。
    ///
    /// 返回 `(新登记块身份, 因容量被逐的条目)`。内容不在设备 ⇒ **不占槽**
    /// (`slot = None`);容量收口沿用树的 `cap`(逐出只摘树条目,不碰槽)。
    // 结构性豁免(2026-11-02 clippy 清理):
    //   clippy::type_complexity —— 类型面 = 派发/表项签名,别名会挡住可读性
    #[allow(clippy::type_complexity)]
    pub fn register_chain_offloaded(
        &mut self,
        tokens: &[u32],
    ) -> StoreResult<(Vec<ChainHash>, Vec<(ChainHash, Option<u32>)>)> {
        self.register_chain_offloaded_tagged(tokens, &[])
    }

    /// 同 [`Self::register_chain_offloaded`],但带逐块多模态指纹。
    ///
    /// ⚠️ 盘上重建不知道图像内容 ⇒ 调用方**只传 `&[]`**(纯文本)或显式指纹;
    /// 传空时含图链会以"纯文本身份"入树,因此**永远不会**被带指纹的活请求命中
    /// (宁可少用,也不许把旧图当新图)。
    #[allow(clippy::type_complexity)]
    pub fn register_chain_offloaded_tagged(
        &mut self,
        tokens: &[u32],
        tags: &[BlockTag],
    ) -> StoreResult<(Vec<ChainHash>, Vec<(ChainHash, Option<u32>)>)> {
        let up = self.tree.insert_offloaded(tokens, tags);
        // **响亮拒绝而非无声吞**:本口是“无设备槽重建”⇒ `insert_one(slot=None)`
        // 结构上不会重绑;`rebound` 非空 = 上游判据失守(静默丢它会漏掉
        // 引用账与幽灵宿主副本,正是 2026-10-24 毒化案的同类)。
        if !up.rebound.is_empty() {
            return Err(StoreError::Invariant(format!(
                "盘/宿主重建路径不得出现重绑(收到 {} 项)—— 上游判据失守",
                up.rebound.len()
            )));
        }
        let inserted: Vec<ChainHash> = up.inserted.iter().map(|(c, _)| *c).collect();
        for (chain, slot) in &up.evicted {
            self.forget_chain(*chain);
            if let Some(slot) = slot {
                self.pool.decref(*slot)?;
            }
            self.evicted += 1;
        }
        Ok((inserted, up.evicted))
    }

    /// **增量登记**(B-3e-2 第 2b 项):从已注册的链尾续挂本次新增的整块。
    ///
    /// 与 [`Self::register_chain`] 同记账(插入 +1 引用、被逐条目 -1 引用),
    /// 区别只在**代价**:本口每块一次哈希(全 turn O(n)),轮内可调;
    /// `register_chain` 从根重走(全量 O(全长),turn 收口用)。
    pub fn register_chain_inc(
        &mut self,
        parent0: ChainHash,
        blocks: &[(&[u32], u32)],
    ) -> StoreResult<CacheUpdate> {
        self.register_chain_inc_tagged(parent0, blocks, &[])
    }

    /// 同 [`Self::register_chain_inc`],但带**逐块多模态指纹**(见 `match_prefix_tagged`)。
    pub fn register_chain_inc_tagged(
        &mut self,
        parent0: ChainHash,
        blocks: &[(&[u32], u32)],
        tags: &[BlockTag],
    ) -> StoreResult<CacheUpdate> {
        let pool = &self.pool;
        let keep = |_h: ChainHash, slot: Option<u32>| slot.is_some_and(|s| pool.refs(s) > 1);
        let up = self.tree.insert_inc_keep(parent0, blocks, tags, &keep);
        let mut out = CacheUpdate::default();
        self.apply_tree_update(up, &mut out)?;
        Ok(out)
    }

    /// 记一次命中/未命中(身份查询路径;`match_prefix` 自带计数 ——
    /// 同一次查询不要两条路径都调)。
    pub fn note_probe(&mut self, hit: bool) {
        if hit {
            self.hits += 1;
        } else {
            self.misses += 1;
        }
    }

    /// 触达一组已有链块（session-local 命中路径必须走这里刷新 LRU access；
    /// 否则命中很新的会话在容量淘汰眼里仍是“最老”，会被先踢掉）。
    pub fn touch_chains(&mut self, chains: &[ChainHash]) {
        for h in chains {
            self.tree.touch(*h);
        }
    }

    /// 按容量驱逐 `n` 个叶(压力面/策略面共用);返回被逐条目。
    pub fn evict_cached(&mut self, n: usize) -> StoreResult<Vec<(ChainHash, Option<u32>)>> {
        let batch = self.tree.evict(n);
        for (chain, slot) in &batch {
            self.forget_chain(*chain);
            if let Some(slot) = slot {
                self.pool.decref(*slot)?;
            }
        }
        self.evicted += batch.len() as u64;
        Ok(batch)
    }

    /// 驱逐候选(**叶 + 未被保护**;两腿候选合并由关系层做)。
    pub fn evict_candidates(&self, protect: &[ChainHash]) -> Vec<EvictCandidate> {
        self.tree
            .leaves()
            .into_iter()
            .filter(|(chain, _, _)| !protect.contains(chain))
            .map(|(chain, last_use, slot)| EvictCandidate {
                leg: Leg::Kv,
                tier: if slot.is_some() {
                    Tier::Gpu
                } else {
                    Tier::Host
                },
                bytes: self.block_bytes,
                last_use,
                protect_weight: 0,
                chain: Some(chain),
                snap: None,
                session: self.session_of(chain),
                depth: self.depth_of(chain),
            })
            .collect()
    }

    /// **软保护候选**：与 [`Self::evict_candidates`] 相同，但保护块**仍入候选**，
    /// 只带高权重；Host/Disk 可以降级它，Drop 由上层 `protected_tail_span` 兜底。
    pub fn evict_candidates_soft(&self, protect: &[ChainHash]) -> Vec<EvictCandidate> {
        self.tree
            .leaves()
            .into_iter()
            .map(|(chain, last_use, slot)| EvictCandidate {
                leg: Leg::Kv,
                tier: if slot.is_some() {
                    Tier::Gpu
                } else {
                    Tier::Host
                },
                bytes: self.block_bytes,
                last_use,
                protect_weight: if protect.contains(&chain) {
                    crate::policy::PROTECT_WEIGHT
                } else {
                    0
                },
                chain: Some(chain),
                snap: None,
                session: self.session_of(chain),
                depth: self.depth_of(chain),
            })
            .collect()
    }

    /// **标记条目在宿主层**(S6:KP 腿的盘层搬运用):摘掉设备绑定(**槽还池**),
    /// 条目留在树里(`locate` 从此归 `Tier::Host`)。返回原绑定槽(若有)。
    pub fn mark_host(&mut self, chain: ChainHash) -> StoreResult<Option<u32>> {
        match self.tree.set_slot(chain, None) {
            None => Err(StoreError::Unknown(format!("块 {chain:?} 不在缓存树里"))),
            Some(slot) => {
                if let Some(s) = slot {
                    self.pool.decref(s)?;
                }
                Ok(slot)
            }
        }
    }

    /// **盘上孤儿**：刚刚离树、但盘上仍有副本的块身份。
    ///
    /// 树是身份索引：条目一离树，盘文件就再也匹配不到（内容不可达、却仍占
    /// 盘预算）。`Rel` 在安全点取走这份名单，去盘层出账并把路径交给 engine
    /// 删除（store 不做 I/O）。
    pub fn take_disk_orphans(&mut self) -> Vec<ChainHash> {
        std::mem::take(&mut self.disk_orphans)
    }

    /// 记一条「离树但盘上还有」的块（幂等；不在盘上则无操作）。
    fn note_disk_orphan(&mut self, chain: ChainHash) {
        if self.tree.get(chain).is_some_and(|e| e.on_disk) {
            self.disk_orphans.push(chain);
        }
    }

    /// **盘上有该内容副本**（树上的盘层标记；由 `Rel` 在盘层 spill/evict 时维护）。
    pub fn is_disk_backed(&self, chain: ChainHash) -> bool {
        self.tree.get(chain).is_some_and(|e| e.on_disk)
    }

    /// 标记/清除盘层副本（`Rel` 的盘层 commit 唯一调用点）。
    pub fn set_disk_backed(&mut self, chain: ChainHash, on_disk: bool) {
        self.tree.set_disk(chain, on_disk);
    }

    /// 定位一块(内容身份 → 所在层)。
    pub fn locate(&self, chain: ChainHash) -> Option<Tier> {
        self.tree.get(chain).map(|e| {
            if e.slot.is_some() {
                Tier::Gpu
            } else {
                Tier::Host
            }
        })
    }

    /// **链级可下沉评估**(§14.6 律):整条链(从根到 `tail`)能不能一起下沉,
    /// 返回**设备上可搬的块数**(`None` = 本链不该出票)。
    ///
    /// 判据(逐块;任一不满足即 `None` —— **半截链 = 不可复用碎片,禁**):
    /// 1. 链上每块都在树里(身份链完整);
    /// 2. **设备块**引用 = 1(缓存独占;会话在持 = 活跃面 ⇒ 整条不出票);
    /// 3. 已在宿主的块幂等跳过(同链/他链已搬走它);全链都在宿主 ⇒ `None`
    ///    (无槽可腾,别出空票)。
    pub fn chain_down_span(&self, tail: ChainHash) -> Option<usize> {
        let blocks = self.tree.chain_of(tail);
        if blocks.is_empty() {
            return None; // 链尾不在树里
        }
        let mut span = 0usize;
        for b in &blocks {
            if let Some(slot) = b.slot {
                if self.pool.refs(slot) != 1 {
                    return None; // 活跃面:整条链不出票
                }
                span += 1;
            }
        }
        (span > 0).then_some(span)
    }

    /// **从链尾向内连续在宿主的块数**（宿主腾位的整枝票长）。
    ///
    /// 与 [`Self::droppable_tail_span`] 对称：宿主票必须只跨**连续的宿主块**，
    /// 落到设备块上就会把"腾宿主位"记成"腾设备槽"，账面会虚。
    pub fn host_droppable_tail_span(&self, tail: ChainHash) -> usize {
        let mut n = 0usize;
        for b in self.tree.chain_of(tail).iter().rev() {
            if b.slot.is_some() {
                break;
            }
            n += 1;
        }
        n
    }

    /// **从链尾向内连续可丢的设备块数**（`prune_branch` 的真实可达长度）。
    ///
    /// 判据：从尾往根走，遇到第一块 **`refs != 1`**（被会话/活跃 turn 持着）
    /// 或 **已无设备槽**（宿主块腾不出设备槽）即停。`collapsible_span` 只看
    /// 分叉点，可能跨过这样的块；计划器的 `span` 必须再与本值取小，否则
    /// 腾位量虚高（2026-11-08 池毒化：共享前缀被钉住时整链不可下沉）。
    pub fn droppable_tail_span(&self, tail: ChainHash) -> usize {
        let mut n = 0usize;
        for b in self.tree.chain_of(tail).iter().rev() {
            let Some(slot) = b.slot else { break };
            if self.pool.refs(slot) != 1 {
                break;
            }
            n += 1;
        }
        n
    }

    /// 链块序(逻辑序,根→尾;`slot = None` = 已在宿主层)。
    pub fn chain_of(&self, tail: ChainHash) -> Vec<MatchedBlock> {
        self.tree.chain_of(tail)
    }

    /// 链长(该身份回到根的块数;含 host 格)。
    pub fn chain_len(&self, tail: ChainHash) -> usize {
        self.tree.chain_of(tail).len()
    }

    /// **链上分叉节点的边界偏移**（token offset，页对齐；升序）。
    ///
    /// 分叉节点 = 树上 `children >= 2` 的块（两条不同分支的共同父）。
    /// 它的**末端**就是两条分支共同可恢复的最后一个页边界（快照锚点位置）。
    /// `page == 0` ⇒ 空（无页几何就没有可恢复边界）。
    pub fn fork_boundaries(&self, tail: ChainHash, page: usize) -> Vec<usize> {
        if page == 0 {
            return Vec::new();
        }
        let mut out = Vec::new();
        for (i, b) in self.tree.chain_of(tail).iter().enumerate() {
            if self.tree.children_of(b.chain) >= 2 {
                out.push((i + 1).saturating_mul(page));
            }
        }
        out
    }

    /// 从零算一条 token 链的链尾身份(一次性;热路径用 [`ChainCursor`])。
    pub fn tail_hash(&self, tokens: &[u32], full_blocks: usize) -> Option<ChainHash> {
        chain::tail_hash(tokens, self.block_tokens, full_blocks, &[])
    }

    /// 同 [`Self::tail_hash`],但带逐块多模态指纹(快照键/播种用)。
    pub fn tail_hash_tagged(
        &self,
        tokens: &[u32],
        full_blocks: usize,
        tags: &[BlockTag],
    ) -> Option<ChainHash> {
        chain::tail_hash(tokens, self.block_tokens, full_blocks, tags)
    }

    /// **摘绑定下沉**(host 卸载的一半:摘绑定 + 还槽)。
    ///
    /// 只允许**缓存独占**的块被下沉(引用数 = 1):还有会话在用 = 响亮拒
    /// (`arch.md` 律④:活跃面的块不许被搬走)。
    pub fn unbind(&mut self, chain: ChainHash) -> StoreResult<()> {
        let Some(entry) = self.tree.get(chain) else {
            return Err(StoreError::Unknown(format!("块 {chain:?} 不在缓存树里")));
        };
        let Some(slot) = entry.slot else {
            return Err(StoreError::Invariant(format!("块 {chain:?} 已无设备绑定")));
        };
        if self.pool.refs(slot) != 1 {
            return Err(StoreError::Invariant(format!(
                "块 {chain:?}(槽 {slot})仍被 {} 个持有者引用,不可下沉(先清理活跃面)",
                self.pool.refs(slot)
            )));
        }
        self.tree.take_slot(chain, slot)?;
        self.pool.decref(slot)?;
        Ok(())
    }

    /// **重绑回灌**(host → 设备的一半:绑槽 + 缓存持一份引用)。
    pub fn rebind(&mut self, chain: ChainHash, slot: u32) -> StoreResult<()> {
        match self.tree.set_slot(chain, Some(slot)) {
            None => Err(StoreError::Unknown(format!("块 {chain:?} 不在缓存树里"))),
            Some(Some(_)) => Err(StoreError::Invariant(format!("块 {chain:?} 已有设备绑定"))),
            Some(None) => {
                self.pool.incref(slot)?;
                Ok(())
            }
        }
    }

    /// **原子换绑**：A 的设备槽直接转给 B（槽引用数不变）。
    ///
    /// 前置由调用方 plan 校验：A 绑定在 `slot`、B 无设备绑定且宿主内容在场。
    /// 本方法只改树：A `slot=None`（转宿主），B `slot=Some(slot)`；槽引用
    /// 不 decref/incref —— 这正是 swap 与“卸载再回灌”的本质区别。
    pub fn swap_bind(&mut self, out: ChainHash, incoming: ChainHash, slot: u32) -> StoreResult<()> {
        let out_slot = self
            .tree
            .get(out)
            .ok_or_else(|| StoreError::Unknown(format!("换出块 {out:?} 不在树里")))?
            .slot;
        if out_slot != Some(slot) {
            return Err(StoreError::Invariant(format!(
                "换出块 {out:?} 树绑定 {out_slot:?} ≠ 槽 {slot}"
            )));
        }
        let incoming_slot = self
            .tree
            .get(incoming)
            .ok_or_else(|| StoreError::Unknown(format!("换入块 {incoming:?} 不在树里")))?
            .slot;
        if incoming_slot.is_some() {
            return Err(StoreError::Invariant(format!(
                "换入块 {incoming:?} 已有设备绑定 {incoming_slot:?}"
            )));
        }
        if self.pool.refs(slot) != 1 {
            return Err(StoreError::Busy(format!(
                "swap 槽 {slot} 引用 {} ≠ 1（活跃面不可换绑）",
                self.pool.refs(slot)
            )));
        }
        self.tree.take_slot(out, slot)?;
        self.tree.set_slot(incoming, Some(slot)).ok_or_else(|| {
            StoreError::Unknown(format!("换入块 {incoming:?} 在 set_slot 时消失"))
        })?;
        Ok(())
    }

    /// 无设备绑定的树条目（Host/Disk 候选；宿主对账用）。
    pub fn unbound_keys(&self) -> Vec<ChainHash> {
        self.tree.unbound_keys()
    }

    /// 丢弃一条缓存条目(host 副本已由上层处理;返回是否真的移除)。
    pub fn drop_entry(&mut self, chain: ChainHash) -> StoreResult<Option<Option<u32>>> {
        self.note_disk_orphan(chain);
        let removed = self.tree.remove(chain);
        if removed.is_some() {
            self.forget_chain(chain);
        }
        if let Some(Some(slot)) = removed {
            self.pool.decref(slot)?;
        }
        Ok(removed)
    }

    /// 统计(报告面)。
    pub fn stats(&self) -> KvStats {
        let cached_blocks = self.tree.len();
        let bound = self.tree.bound_count();
        KvStats {
            slots_total: self.pool.capacity(),
            slots_free: self.pool.free(),
            cached_blocks,
            host_blocks: cached_blocks.saturating_sub(bound),
            disk_blocks: 0,
            gpu_bytes: bound * self.block_bytes,
            hits: self.hits,
            misses: self.misses,
            evicted: self.evicted,
            // 真源在宿主层(`KvStore` 看不到)⇒ 留 0,由 `Rel::report` 合并。
            host_duplicate_landings: 0,
            host_drop_missing: 0,
        }
    }

    /// **可直接搬动的设备面字节**(设备绑定且引用 = 1;S3b §23.2)。
    ///
    /// 真源 = 槽引用账:被会话链/活跃 turn 持着的块不在内 —— 与
    /// `chain_down_span` / `ensure_offloadable` 的判据同一个数(不是两套口径)。
    pub fn movable_bytes(&self) -> usize {
        let mut n = 0usize;
        self.tree.for_each_bound(|slot| {
            if self.pool.refs(slot) == 1 {
                n += 1;
            }
        });
        n * self.block_bytes
    }

    /// **树形引用归因**（T0/T1；纯读）。
    ///
    /// 只按**结构**与**槽引用**分账，不看保护面：
    /// - `shared_prefix_bytes` = `children > 0` 的设备块；
    /// - `evictable_leaf_bytes` = 设备叶且 `refs == 1`；
    /// - `executable_bytes` = `min(collapsible_span, droppable_tail_span)`
    ///   按叶求和（叶→分叉点互不重叠，不会把共享前缀算两次）。
    pub fn tree_account(&self) -> TreeAccount {
        let nodes = self.tree.len();
        let shared_nodes = self.tree.shared_node_count();
        let mut a = TreeAccount {
            nodes,
            shared_nodes,
            shared_prefix_bytes: self.tree.bound_shared_node_count() * self.block_bytes,
            ..TreeAccount::default()
        };
        for (tail, _, slot) in self.tree.leaves() {
            a.leaves += 1;
            let Some(slot) = slot else { continue };
            a.bound_leaves += 1;
            let refs = self.pool.refs(slot);
            if refs == 1 {
                a.evictable_leaves += 1;
                a.evictable_leaf_bytes += self.block_bytes;
                let span = self
                    .tree
                    .collapsible_span(tail)
                    .min(self.droppable_tail_span(tail));
                a.executable_bytes += span.saturating_mul(self.block_bytes);
            } else if refs > 1 {
                a.pinned_leaves += 1;
            }
        }
        a
    }

    /// 可直接 Drop 的设备叶字节（T1 账；不含非叶共享前缀）。
    pub fn evictable_leaf_bytes(&self) -> usize {
        self.tree_account().evictable_leaf_bytes
    }

    /// 整枝塌缩的可执行上界字节（T1 账；按叶→分叉点去重）。
    pub fn executable_bytes(&self) -> usize {
        self.tree_account().executable_bytes
    }

    /// **槽引用 / 可下沉性诊断**(纯读;`/debug/vram` 用)。
    ///
    /// 只读两次遍历:① 全池槽引用分布;② 逐叶链按 `chain_down_span` 的同一
    /// 判据分类(不可下沉 = 链内有设备块 `refs != 1`,或整链已在宿主)。
    /// 任何一类“不可下沉”非零而设备又被缓存满时,腾位就会系统性不足。
    pub fn diag(&self) -> KvDiag {
        let mut d = KvDiag::default();
        for slot in 0..self.pool.capacity() as u32 {
            d.refs_hist[hist_idx(self.pool.refs(slot))] += 1;
        }
        self.tree.for_each_bound(|slot| {
            d.bound_refs_hist[hist_idx(self.pool.refs(slot))] += 1;
        });
        d.tree = self.tree_account();
        for (tail, _, _) in self.tree.leaves() {
            d.chains += 1;
            let blocks = self.tree.chain_of(tail);
            if blocks.is_empty() {
                d.chain_missing += 1;
                d.chain_unavailable += 1;
                continue;
            }
            let mut busy = 0usize;
            let mut dev = 0usize;
            for b in &blocks {
                let Some(slot) = b.slot else { continue };
                dev += 1;
                let refs = self.pool.refs(slot);
                if refs != 1 {
                    busy += 1;
                    if refs == 0 {
                        d.stuck_refs0 += 1;
                    } else {
                        d.stuck_shared += 1;
                    }
                }
            }
            if busy > 0 {
                d.chain_busy += 1;
                d.chain_unavailable += 1;
                d.stuck_blocks += busy;
            } else if dev == 0 {
                d.chain_all_host += 1;
                d.chain_unavailable += 1;
            }
        }
        d
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn toks(n: usize) -> Vec<u32> {
        (0..n as u32).collect()
    }

    fn kv(slots: usize, cap: usize) -> KvStore {
        KvStore::new(slots, crate::id::TOKENS_PER_BLOCK, 1 << 20, cap)
    }

    /// 显式逐设备叶（测试专用）。Phase 2 后 `ensure_for_len` 不再逐缓存；
    /// 需要造槽的用例显式走这条等价路径。
    fn evict_device_cached(m: &mut KvStore, n: usize) -> Vec<(ChainHash, Option<u32>)> {
        let batch = m.tree.evict_device(n);
        for (chain, slot) in &batch {
            m.forget_chain(*chain);
            if let Some(slot) = slot {
                m.pool.decref(*slot).expect("逐出设备叶");
            }
        }
        m.evicted += batch.len() as u64;
        batch
    }

    /// 多叶共享前缀时，宿主让位候选必须去重（否则第二次 Drop = Unknown）。
    #[test]
    fn host_prune_candidates_dedupes_shared_prefix() {
        let t1 = toks(64);
        let mut t2 = toks(32);
        t2.extend(100..132);
        let mut m = kv(16, 16);
        let mut tb: Vec<u32> = Vec::new();
        m.ensure_for_len(&mut tb, t1.len()).expect("T1 块表");
        m.register_chain(&t1, &tb).expect("T1 登记");
        m.release_table(&mut tb).expect("T1 还表");
        tb.clear();
        m.ensure_for_len(&mut tb, t2.len()).expect("T2 块表");
        m.register_chain(&t2, &tb).expect("T2 登记");
        m.release_table(&mut tb).expect("T2 还表");

        let mut hs: Vec<ChainHash> = m.match_prefix(&t1).blocks.iter().map(|b| b.chain).collect();
        hs.extend(m.match_prefix(&t2).blocks.iter().map(|b| b.chain));
        hs.sort();
        hs.dedup();
        for h in hs {
            m.mark_host(h).expect("下沉宿主");
        }

        let cands = m.host_prune_candidates(&[], 16);
        let uniq: BTreeSet<ChainHash> = cands.iter().copied().collect();
        assert_eq!(cands.len(), uniq.len(), "候选不得重复: {cands:?}");
        assert!(cands.len() >= 3, "两叶 + 共享根至少 3 块: {cands:?}");
    }

    /// **溢写候选也按最冷叶优先**（2026-12-03）。
    ///
    /// `tree.leaves()` 是 HashMap 迭代序；若不排序，宿主满时可能先搬
    /// 刚用过的热前缀，冷会话反而留在宿主。门锁住：先登记的 A 比 B 冷，
    /// A 的链尾必须先出现。
    #[test]
    fn host_spill_candidates_start_with_coldest_leaf_tail() {
        let mut m = kv(8, 8);
        let ta = toks(32);
        let tb: Vec<u32> = (100..132).collect();
        for t in [&ta, &tb] {
            let mut table = Vec::new();
            m.ensure_for_len(&mut table, t.len()).expect("块表");
            m.register_chain(t, &table).expect("登记");
            m.release_table(&mut table).expect("归还");
        }
        let a = m.tail_hash(&ta, 1).expect("A 身份");
        let b = m.tail_hash(&tb, 1).expect("B 身份");
        m.mark_host(a).expect("A 入宿主");
        m.mark_host(b).expect("B 入宿主");

        let c = m.host_spill_candidates(&[]);
        assert_eq!(c, vec![a, b], "最冷叶 A 必须先于 B: {c:?}");
        assert!(
            m.host_spill_candidates(&[a]) == vec![b],
            "保护 A 后只应出 B"
        );
    }

    /// **B-3e-2 第 2b 项**:增量登记(从已注册链尾续挂)≡ 全量登记 ——
    /// 命中面/块数/树引用账三件必须一致(否则"轮内登记"就是第二套身份语义)。
    #[test]
    fn incremental_registration_matches_full_registration() {
        let page = crate::id::TOKENS_PER_BLOCK;
        let t = toks(page * 4); // 4 块
                                // ① 全量:一次性登记 4 块
        let mut full = kv(8, 8);
        let mut tbl_full: Vec<u32> = Vec::new();
        full.ensure_for_len(&mut tbl_full, t.len()).expect("块表");
        full.register_chain(&t, &tbl_full).expect("全量登记");
        let hit_full = full.match_prefix(&t);
        assert_eq!(hit_full.matched_blocks, 4, "全量:4 块");
        // ② 增量:第 1 段 2 块(从根起)、第 2 段 2 块(从已注册尾续挂)
        let mut inc = kv(8, 8);
        let mut tbl: Vec<u32> = Vec::new();
        inc.ensure_for_len(&mut tbl, t.len()).expect("块表");
        let root = ChainHash::new(0);
        let up1 = inc
            .register_chain_inc(root, &[(&t[..page], tbl[0]), (&t[page..2 * page], tbl[1])])
            .expect("增量 1 段");
        assert_eq!(up1.inserted.len(), 2, "首段两新块");
        // 段 1 的尾身份 = 从根逐块哈希
        let tail1 = crate::kv::chain::hash_block(
            crate::kv::chain::hash_block(root, &t[..page], 0),
            &t[page..2 * page],
            0,
        );
        let up2 = inc
            .register_chain_inc(
                tail1,
                &[(&t[2 * page..3 * page], tbl[2]), (&t[3 * page..], tbl[3])],
            )
            .expect("增量 2 段");
        assert_eq!(up2.inserted.len(), 2, "第二段两新块");
        let hit_inc = inc.match_prefix(&t);
        assert_eq!(hit_inc.matched_blocks, 4, "增量:也应 4 块(身份链连续)");
        let chains = |h: &PrefixMatch| h.blocks.iter().map(|b| b.chain).collect::<Vec<_>>();
        let slots = |h: &PrefixMatch| h.blocks.iter().map(|b| b.slot).collect::<Vec<_>>();
        assert_eq!(chains(&hit_inc), chains(&hit_full), "两路身份逐块一致");
        assert_eq!(slots(&hit_inc), slots(&hit_full), "两路槽序一致");
        // ③ 重复登记同一段 = 只触达(不重复计引用)
        let up3 = inc
            .register_chain_inc(root, &[(&t[..page], tbl[0])])
            .expect("重复增量");
        assert!(up3.inserted.is_empty(), "已登记的块不得重复插入");
    }

    #[test]
    fn rebind_repoints_tree_entry_to_new_slot() {
        let page = crate::id::TOKENS_PER_BLOCK;
        let t = toks(page * 2);
        let mut m = kv(8, 8);
        let mut tbl = Vec::new();
        m.ensure_for_len(&mut tbl, t.len()).expect("块表");
        m.register_chain(&t, &tbl).expect("首登");
        // 重算同一内容到**新槽**(模拟“复用面裁短 ⇒ 从更早处重算写新槽”)
        let mut tbl2 = Vec::new();
        m.ensure_for_len(&mut tbl2, t.len()).expect("新块表");
        assert_ne!(tbl, tbl2, "新槽必须不同");
        let up = m.register_chain(&t, &tbl2).expect("重绑");
        assert_eq!(up.inserted.len(), 2, "两块都要重绑(engine 据此认领)");
        assert!(up.host_drop.is_empty(), "旧绑定在设备 ⇒ 无宿主副本要丢");
        let hit = m.match_prefix(&t);
        assert_eq!(
            hit.blocks.iter().map(|b| b.slot).collect::<Vec<_>>(),
            tbl2.iter().map(|s| Some(*s)).collect::<Vec<_>>(),
            "树绑定必须指向新槽"
        );
        assert!(
            tbl.iter().all(|s| m.slot_refs(*s) == 1),
            "旧槽的**树**引用必须释放(旧的会话引用另算 —— 本用例未 release_table)"
        );
        assert!(
            tbl2.iter().all(|s| m.slot_refs(*s) == 2),
            "新槽 = 会话 + 树双持 ⇒ 可沉(refs==2 是下沉前置)"
        );
    }

    #[test]
    fn alloc_grow_release_roundtrip_matches_engine_semantics() {
        let mut m = kv(4, 0);
        let mut table = Vec::new();
        m.ensure_for_len(&mut table, 1).expect("1 tok");
        assert_eq!(table.len(), 1, "1 token 也要 1 块");
        assert_eq!(m.slots_free(), 3);
        m.ensure_for_len(&mut table, 64).expect("64 tok");
        assert_eq!(table.len(), 2, "64 tok @ page32 = 2 块");
        m.ensure_for_len(&mut table, 64).expect("幂等");
        assert_eq!(m.slots_free(), 2);
        m.release_table(&mut table).expect("归还");
        assert!(table.is_empty());
        assert_eq!(m.slots_free(), 4);
    }

    #[test]
    fn exhaustion_is_loud_and_transactional() {
        let mut m = kv(2, 0);
        let mut table = Vec::new();
        let err = m.ensure_for_len(&mut table, 100).expect_err("池不足必须拒");
        assert!(matches!(err, StoreError::Exhausted(_)), "得 {err:?}");
        assert!(format!("{err}").contains("纯分配不足"), "{err}");
        assert!(table.is_empty(), "事务性:失败不留半截块表");
        assert_eq!(m.slots_free(), 2);
    }

    #[test]
    fn refcount_shared_blocks_free_on_last() {
        let mut m = kv(4, 0);
        let mut a = Vec::new();
        m.ensure_for_len(&mut a, 32).expect("A");
        let shared = a[0];
        m.incref(shared).expect("共享"); // ref = 2: A + B
        m.decref(shared).expect("A 释放"); // ref = 1
        assert_eq!(m.slots_free(), 3, "还有 B 持有 ⇒ 不回池");
        m.decref(shared).expect("B 释放");
        assert_eq!(m.slots_free(), 4, "归零才回池");
    }

    #[test]
    fn pressure_eviction_frees_cache_held_blocks() {
        let mut m = kv(8, 8);
        let mut ta = Vec::new();
        m.ensure_for_len(&mut ta, 8 * 32).expect("A 建链");
        let toks_a = toks(8 * 32);
        let up = m.register_chain(&toks_a, &ta).expect("登记缓存");
        assert_eq!(up.inserted.len(), 8);
        m.release_table(&mut ta)
            .expect("归还 A(缓存持引 ⇒ 块不回池)");
        assert_eq!(m.slots_free(), 0, "缓存应持有全部 8 块");

        let evicted = m.evict_cached(8).expect("显式逐缓存");
        assert_eq!(evicted.len(), 8, "逐出的正是 A 的 8 块");
        let mut tb = Vec::new();
        m.ensure_for_len(&mut tb, 8 * 32).expect("纯分配放行");
        assert_eq!(tb.len(), 8);
        let err = m.ensure_for_len(&mut tb, 9 * 32).expect_err("真耗尽");
        assert!(format!("{err}").contains("纯分配不足"), "{err}");
    }

    #[test]
    fn cache_hit_is_content_addressed_and_survives_slot_recycling() {
        let mut m = kv(4, 8);
        let toks_a = toks(64);
        let mut ta = Vec::new();
        m.ensure_for_len(&mut ta, 64).expect("A 建链");
        m.register_chain(&toks_a, &ta).expect("登记");
        let tail = m.tail_hash(&toks_a, 2).expect("尾身份");
        assert_eq!(m.locate(tail), Some(Tier::Gpu));
        m.release_table(&mut ta).expect("A 归还");

        // 复现"槽被回收 + 复用"：登记后把 A 的块逐出(等价于槽被回收)
        let evicted = m.evict_cached(2).expect("逐缓存");
        assert_eq!(evicted.len(), 2);
        assert_eq!(m.slots_free(), 4, "槽真的回池了");
        assert_eq!(m.locate(tail), None, "条目一起消失 ⇒ 不会假命中");

        // 同一段内容再来一次：重新登记,身份一致(内容地址,与槽号无关)
        let mut tb = Vec::new();
        m.ensure_for_len(&mut tb, 64).expect("B 建链");
        let m2 = m.match_prefix(&toks_a);
        assert_eq!(m2.matched_blocks, 0, "已被逐 ⇒ 未命中(不是假命中)");
        m.register_chain(&toks_a, &tb).expect("重新登记");
        let m3 = m.match_prefix(&toks_a);
        assert_eq!(m3.matched_blocks, 2, "同内容 ⇒ 命中,且槽号可能已换");
        assert_eq!(m3.tail, Some(tail), "内容身份不随槽号变");
    }

    #[test]
    fn host_binding_is_invisible_to_slots_but_keeps_identity() {
        let mut m = kv(4, 8);
        let toks_a = toks(32);
        let mut ta = Vec::new();
        m.ensure_for_len(&mut ta, 32).expect("建链");
        m.register_chain(&toks_a, &ta).expect("登记");
        let tail = m.tail_hash(&toks_a, 1).expect("尾身份");
        m.release_table(&mut ta).expect("会话归还(缓存独占)");

        m.unbind(tail).expect("下沉");
        assert_eq!(m.locate(tail), Some(Tier::Host), "层变 host");
        assert_eq!(m.slots_free(), 4, "槽已还池");
        assert_eq!(m.match_prefix(&toks_a).matched_blocks, 1, "host 条目仍命中");
        assert_eq!(
            m.match_prefix(&toks_a).blocks[0].slot,
            None,
            "设备上没有副本"
        );

        // 回灌:会话拿一个**新的**槽(旧槽早已被复用),再重绑
        let mut table = Vec::new();
        m.ensure_for_len(&mut table, 32).expect("分配新槽");
        m.rebind(tail, table[0]).expect("重绑");
        let hit = m.match_prefix(&toks_a);
        assert_eq!(hit.blocks[0].slot, Some(table[0]), "绑定换成新槽,身份不变");
        m.release_table(&mut table).expect("收拾");
    }

    #[test]
    fn unbind_refuses_while_a_session_holds_the_block() {
        let mut m = kv(4, 8);
        let toks_a = toks(32);
        let mut ta = Vec::new();
        m.ensure_for_len(&mut ta, 32).expect("建链");
        m.register_chain(&toks_a, &ta).expect("登记"); // 会话 + 缓存 = refs 2
        let tail = m.tail_hash(&toks_a, 1).expect("尾身份");
        let err = m.unbind(tail).expect_err("活跃面不可下沉");
        assert!(matches!(err, StoreError::Invariant(_)), "得 {err:?}");
        assert!(format!("{err}").contains("持有者"), "{err}");
    }

    /// **槽复用不撞快照键(回归,迁自 engine `blocks.rs`)** —— 该用例随双份账房
    /// 删除而迁入接手侧:物理槽会被回收复用;快照键(游标)与缓存身份(树)都走
    /// **内容身份** ⇒ 复用槽的不同内容不产生同一键(旧实现键 = 物理槽号 ⇒ 撞 = 假命中)。
    #[test]
    fn recycled_slots_do_not_forge_snapshot_keys() {
        let bs = 4usize; // 本测用小页(4 token),池 4 槽
        let mut m = KvStore::new(4, bs, 1 << 20, 4);
        let toks_a: Vec<u32> = (0..8).collect(); // 2 块
        let mut ta = Vec::new();
        m.ensure_for_len(&mut ta, 8).expect("A 块表");
        m.register_chain(&toks_a, &ta).expect("A 登记缓存");
        let a_tail_slot = *ta.last().expect("A 尾块");
        m.release_table(&mut ta).expect("A 会话归还(缓存持引)");

        // B:更大的链压进来 ⇒ 缓存被逐、槽回池并被复用
        let toks_b: Vec<u32> = (500..516).collect(); // 4 块
        let evicted = m.evict_cached(2).expect("显式逐缓存");
        assert_eq!(evicted.len(), 2, "先腾出 A 的两块");
        let mut tb = Vec::new();
        m.ensure_for_len(&mut tb, 16).expect("纯分配放行");
        assert!(
            tb.contains(&a_tail_slot),
            "前提:槽 {a_tail_slot} 确实被复用(tb={tb:?})"
        );
        m.register_chain(&toks_b, &tb).expect("B 登记缓存");

        // 身份:游标 ≡ 缓存树,且不随槽号走
        let pm = m.match_prefix(&toks_b);
        assert_eq!(pm.matched_blocks, tb.len(), "B 全链命中");
        let mut cur_b = ChainCursor::new();
        let key_b = cur_b.advance(bs, &toks_b, tb.len(), &[]).expect("B 链");
        assert_eq!(key_b, pm.blocks[tb.len() - 1].chain, "游标 ≡ 缓存身份");

        let mut cur_a = ChainCursor::new();
        let key_a = cur_a.advance(bs, &toks_a, 2, &[]).expect("A 链");
        assert_ne!(key_a, key_b, "槽复用不得制造同一快照键(旧实现会撞)");
    }

    /// **身份一致性(HARD)**:游标(增量)算出的链尾身份必须与缓存树条目的
    /// 身份**逐位相等** —— 快照键(游标)与跨会话匹配(树)认同一条身份链。
    /// 这是 S3-2 接线后 engine 两处身份不漂移的机器门。
    #[test]
    fn cursor_identity_equals_cache_entry_identity() {
        let mut m = kv(4, 8);
        let tokens = toks(64);
        let mut table = Vec::new();
        m.ensure_for_len(&mut table, 64).expect("块表");
        m.register_chain(&tokens, &table).expect("登记");

        let pm = m.match_prefix(&tokens);
        assert_eq!(pm.matched_blocks, 2);
        let mut cur = ChainCursor::new();
        let got = cur
            .advance(crate::id::TOKENS_PER_BLOCK, &tokens, 2, &[])
            .expect("游标");
        assert_eq!(got, pm.blocks[1].chain, "游标身份 ≡ 缓存条目身份");
        assert_eq!(Some(got), m.tail_hash(&tokens, 2), "游标 ≡ 从零算");
    }

    /// **链级可下沉评估(§14.6)**:整条链要么全可搬、要么不出票。
    #[test]
    fn chain_down_span_walks_the_whole_path() {
        let mut m = kv(8, 8);
        let toks_a = toks(96); // 3 块
        let mut ta = Vec::new();
        m.ensure_for_len(&mut ta, 96).expect("建链");
        m.register_chain(&toks_a, &ta).expect("登记");
        let tail = m.tail_hash(&toks_a, 3).expect("尾身份");
        // 会话仍持有 ⇒ 活跃面 ⇒ 整条不出票
        assert_eq!(m.chain_down_span(tail), None, "活跃面不得出票");
        m.release_table(&mut ta).expect("归还(缓存独占)");
        assert_eq!(m.chain_down_span(tail), Some(3), "整条设备驻留");

        // 沉尾块 ⇒ 设备块数 2,仍可整条沉(幂等跳过已在宿主的块)
        m.unbind(tail).expect("沉尾块");
        assert_eq!(m.chain_down_span(tail), Some(2));

        // 全链沉完 ⇒ 无槽可腾 ⇒ 不出空票
        let blocks = m.chain_of(tail);
        assert_eq!(blocks.len(), 3, "链 = 根→尾三块");
        for b in blocks.iter().rev() {
            if b.slot.is_some() {
                m.unbind(b.chain).expect("沉");
            }
        }
        assert_eq!(m.chain_down_span(tail), None, "全链在宿主 ⇒ 不出票");
        assert_eq!(
            m.chain_down_span(crate::id::ChainHash::new(0xDEAD)),
            None,
            "不在账"
        );
    }

    /// **腾设备槽只逐设备叶**:host 叶被逐腾不出槽、白丢内容(§16 定谳)。
    #[test]
    fn capacity_eviction_skips_host_leaves_so_slots_actually_free() {
        let mut m = kv(3, 8); // 池 3 槽
                              // 链 A(2 块):尾块沉 host ⇒ A 只占 1 设备槽
        let toks_a = toks(64);
        let mut ta = Vec::new();
        m.ensure_for_len(&mut ta, 64).expect("A 建链");
        m.register_chain(&toks_a, &ta).expect("A 登记");
        let tail_a = m.tail_hash(&toks_a, 2).expect("A 尾");
        m.release_table(&mut ta).expect("A 归还");
        m.unbind(tail_a).expect("A 尾沉 host");
        assert_eq!(m.locate(tail_a), Some(Tier::Host));
        assert_eq!(m.slots_free(), 2);

        // 链 B(2 块)⇒ 设备槽满
        let toks_b: Vec<u32> = (1000..1064).collect();
        let mut tb = Vec::new();
        m.ensure_for_len(&mut tb, 64).expect("B 建链");
        m.register_chain(&toks_b, &tb).expect("B 登记");
        let tail_b = m.tail_hash(&toks_b, 2).expect("B 尾");
        m.release_table(&mut tb).expect("B 归还");
        assert_eq!(m.slots_free(), 0, "A头 + B两块 = 3 槽满");

        // 增长 1 块 ⇒ 显式逐设备叶:A 尾(host 叶,LRU 更老)必须被跳过,逐 B 尾
        let evicted = evict_device_cached(&mut m, 1);
        assert_eq!(evicted.len(), 1, "只需要一个槽:{evicted:?}");
        assert_eq!(evicted[0].0, tail_b, "逐的是设备叶(B 尾)");
        assert_eq!(
            m.locate(tail_a),
            Some(Tier::Host),
            "host 叶不得被逐设备路径逐掉"
        );
        let mut tc = Vec::new();
        m.ensure_for_len(&mut tc, 32).expect("纯分配");
        assert_eq!(tc.len(), 1);
    }

    /// **死枝自走**(2026-10-24 前缀无感删除):把"与活链划清界限"的那一块身份
    /// 摘掉之后,它的**父块自动变叶**(`PrefixTree::remove` 里 children 归零 ⇒
    /// 进 `leaf_lru`)⇒ 下一次容量驱逐**优先收它**,活链的兄弟分支一根不动。
    ///
    /// 这就是"不主动删、只让它变成可回收的死枝"的机械证明。
    ///
    /// 结构(内容身份树;分叉点共享同一块身份):
    /// ```
    ///   F ── d1 ── d2        ← 死枝(删段+旧后缀);d2 = "被原地改写/划清界限"的那块
    ///    └── s               ← 活链(新链后缀)
    /// ```
    /// 注:登记更长的链会把同内容块**重绑**到新槽(旧槽引用归零),这是树的既有语义。
    #[test]
    fn dead_branch_becomes_leaf_and_is_collected_first() {
        // 池给足(建树阶段的容量驱逐会干扰结构);压力留到后面显式施加
        let mut m = kv(10, 12);
        let fork: Vec<u32> = toks(32); // F:1 块
        let mk = |extra: u32| {
            let mut t = fork.clone();
            t.extend(extra..extra + 32);
            t
        };
        let (t_d1, t_d2, t_s) = (
            mk(1000),
            {
                let mut t = mk(1000);
                t.extend(2000..2032);
                t
            },
            mk(3000),
        );

        for toks_ in [&fork, &t_d1, &t_d2, &t_s] {
            let mut tab = Vec::new();
            m.ensure_for_len(&mut tab, toks_.len()).expect("建链");
            m.register_chain(toks_, &tab).expect("登记");
            m.release_table(&mut tab).expect("还表(= turn 收尾)");
        }
        let (d1, d2, s) = (
            m.tail_hash(&t_d1, 2).expect("d1"),
            m.tail_hash(&t_d2, 3).expect("d2"),
            m.tail_hash(&t_s, 2).expect("s"),
        );
        let fork_h = m.tail_hash(&fork, 1).expect("F");

        eprintln!(
            "[dbg] cands={:?}",
            m.evict_candidates(&[])
                .iter()
                .map(|c| c.chain)
                .collect::<Vec<_>>()
        );
        let leaf_has = |m: &KvStore, h| m.evict_candidates(&[]).iter().any(|c| c.chain == Some(h));
        assert!(leaf_has(&m, d2), "d2 是叶");
        assert!(leaf_has(&m, s), "s 是叶");
        assert!(!leaf_has(&m, d1), "d1 还不是叶(下面挂着 d2)");
        assert!(!leaf_has(&m, fork_h), "分叉点 F 有活孩子 ⇒ 不是叶");

        // **划清界限**:d2 的身份被摘(等价于"被原地改写的那几页")
        assert!(m.drop_chain(d2).expect("摘 d2"), "d2 在树里");
        assert!(leaf_has(&m, d1), "摘掉孩子 ⇒ d1 自动变叶 ⇒ 可回收");
        assert!(!leaf_has(&m, fork_h), "F 仍有活孩子 s ⇒ 不该变叶");

        // 逼一次容量驱逐:要的块数 = 当前空槽 + 1 ⇒ 显式逐 1 个设备叶
        let free = m.slots_free();
        let evicted = evict_device_cached(&mut m, 1);
        assert!(!evicted.is_empty(), "必须发生驱逐(空槽 {free})");
        assert_eq!(evicted[0].0, d1, "收的必须是死枝 d1(叶 + 更冷),不是活链 s");
        assert_eq!(m.locate(d1), None, "死枝 d1 已被回收");
        assert!(m.locate(s).is_some(), "活链 s 一根不动");
        assert!(m.locate(fork_h).is_some(), "分叉点 F 不动");
        let mut extra = Vec::new();
        m.ensure_for_len(&mut extra, (free + 1) * crate::id::TOKENS_PER_BLOCK)
            .expect("纯分配");
    }

    /// **快照分叉边界**（`fork_boundaries`）：树上 `children >= 2` 的块末端
    /// 就是两条分支共同的最后一个可恢复页边界（G1 分叉锚点的坐标源）。
    #[test]
    fn fork_boundaries_find_shared_parent() {
        let mut m = kv(12, 16);
        let page = m.block_tokens();
        let fork = toks(32);
        let mut long_a = fork.clone();
        long_a.extend(100..132);
        let mut long_b = fork.clone();
        long_b.extend(200..232);
        for t in [&long_a, &long_b] {
            let mut tab = Vec::new();
            m.ensure_for_len(&mut tab, t.len()).expect("建链");
            m.register_chain(t, &tab).expect("登记");
            m.release_table(&mut tab).expect("还表");
        }
        let tail_a = m.tail_hash(&long_a, 2).expect("A 尾");
        let tail_b = m.tail_hash(&long_b, 2).expect("B 尾");
        assert_eq!(
            m.fork_boundaries(tail_a, page),
            vec![page],
            "分叉点 = 第一块末端"
        );
        assert_eq!(m.fork_boundaries(tail_b, page), vec![page]);
        // 另一条单链与上面两条毫无共享：没有任何分叉节点。
        let solo = toks(16);
        let mut tab = Vec::new();
        m.ensure_for_len(&mut tab, solo.len()).expect("建链");
        m.register_chain(&solo, &tab).expect("登记");
        let tail_solo = m.tail_hash(&solo, 1).expect("solo 尾");
        assert!(m.fork_boundaries(tail_solo, page).is_empty(), "单链无分叉");
        assert!(m.fork_boundaries(tail_solo, 0).is_empty(), "page=0 ⇒ 空");
    }

    /// 叶级候选面(驱逐/退化下沉)**仍只出叶**且 protect 有效。
    #[test]
    fn evict_candidates_are_leaves_only_and_protect_wins() {
        let mut m = kv(8, 8);
        let toks_a = toks(64);
        let mut ta = Vec::new();
        m.ensure_for_len(&mut ta, 64).expect("建链");
        m.register_chain(&toks_a, &ta).expect("登记");
        let first = m.tail_hash(&toks_a, 1).expect("首块身份");
        let tail = m.tail_hash(&toks_a, 2).expect("尾身份");
        let cands = m.evict_candidates(&[]);
        assert_eq!(cands.len(), 1, "只有叶可逐:{cands:?}");
        assert_eq!(cands[0].chain, Some(tail));
        assert_eq!(cands[0].bytes, 1 << 20);
        assert!(m.evict_candidates(&[tail]).is_empty(), "保护面绝不入候选");
        assert_ne!(first, tail, "两块身份不同");
    }

    /// **诊断面自检**：`diag()` 对“不可下沉”的归因必须与 `chain_down_span` 同源。
    ///
    /// 2026-11-08 池毒化立案：整链下沉的闸门是“链内每块 refs == 1”。
    /// 这里用“会话仍持表”造 refs=2，再断言诊断把它归到 `chain_busy/stuck_shared`，
    /// 还表后回到可下沉 —— 防止诊断自己成为新的“第二套规范”。
    #[test]
    fn diag_attributes_unsinkable_chain_to_refs() {
        let mut m = kv(8, 8);
        let toks_a = toks(64); // 2 块
        let mut ta = Vec::new();
        m.ensure_for_len(&mut ta, 64).expect("建链");
        m.register_chain(&toks_a, &ta).expect("登记"); // 表 1 + 树 1 ⇒ refs=2
        let tail = m.tail_hash(&toks_a, 2).expect("尾身份");

        let d = m.diag();
        assert_eq!(d.chains, 1, "{d:?}");
        assert_eq!((d.chain_busy, d.chain_unavailable), (1, 1), "{d:?}");
        assert_eq!(d.stuck_shared, 2, "两块都被会话持着：{d:?}");
        assert_eq!(d.bound_refs_hist[2], 2, "{d:?}");
        assert!(m.chain_down_span(tail).is_none(), "整链不可下沉");

        m.release_table(&mut ta).expect("会话归还");
        let d = m.diag();
        assert_eq!(
            (d.chain_busy, d.chain_unavailable, d.stuck_shared),
            (0, 0, 0),
            "缓存独占 ⇒ 链可下沉：{d:?}"
        );
        assert_eq!(d.bound_refs_hist[1], 2, "{d:?}");
        assert_eq!(m.chain_down_span(tail), Some(2));
    }

    /// **归属表生命周期**：树条目离开时 `owners` 必须同步删除。
    ///
    /// 旧实现只增不减：长驻服务里每出现一条新前缀就多一条永久记录，
    /// 且 session id 复用后 `session_of` 会串到旧会话。
    #[test]
    fn owners_are_forgotten_when_tree_entry_leaves() {
        let mut m = kv(8, 8);
        let toks_a = toks(64);
        let mut ta = Vec::new();
        m.ensure_for_len(&mut ta, 64).expect("建链");
        m.register_chain_owned(&toks_a, &ta, 7).expect("登记");
        let tail = m.tail_hash(&toks_a, 2).expect("尾身份");
        assert_eq!(m.session_of(tail), 7);
        assert!(m.drop_chain(tail).expect("摘链"));
        assert_eq!(
            m.session_of(tail),
            crate::policy::NO_SESSION,
            "drop_chain 后归属必须清空"
        );

        // 容量驱逐路径同理。
        let mut m2 = kv(8, 8);
        let toks_b = toks(96);
        let mut tb = Vec::new();
        m2.ensure_for_len(&mut tb, 96).expect("建链");
        m2.register_chain_owned(&toks_b, &tb, 9).expect("登记");
        let tail_b = m2.tail_hash(&toks_b, 3).expect("尾身份");
        assert_eq!(m2.session_of(tail_b), 9);
        let evicted = m2.evict_cached(1).expect("逐缓存");
        assert_eq!(evicted[0].0, tail_b, "逐出的应是叶");
        assert_eq!(
            m2.session_of(tail_b),
            crate::policy::NO_SESSION,
            "evict_cached 后归属必须清空"
        );
    }

    /// **归还块表的事务性**：预检失败不得清表/减引用，否则调用方重试会双扣。
    #[test]
    fn release_table_validates_before_mutating() {
        let mut m = kv(8, 8);
        let mut table = Vec::new();
        m.ensure_for_len(&mut table, 64).expect("建表");
        let slot0 = table[0];
        let mut bad = vec![slot0, slot0];
        let err = m.release_table(&mut bad).expect_err("表内重复槽必须拒");
        assert!(matches!(err, StoreError::Invariant(_)), "得 {err:?}");
        assert_eq!(bad, vec![slot0, slot0], "失败不得清表");
        assert_eq!(m.slot_refs(slot0), 1, "失败不得减引用");
        m.release_table(&mut table).expect("合法表归还");
        assert!(table.is_empty());
    }

    /// **容量收口不得摘掉仍被活跃会话/在飞面引用的设备叶**（refs > 1）。
    /// 旧实现只按 leaf LRU 摘树，refs>1 也只防止槽被回收，树条目照样被删 ⇒
    /// 活跃链在下一次命中时断链（2026-12-16 现场 2903→2189）。
    #[test]
    fn capacity_trim_never_evicts_referenced_device_leaves() {
        // cap=2：A 两块的树容量已经满。
        let mut m = kv(8, 2);
        let a = toks(64);
        let mut ta = Vec::new();
        m.ensure_for_len(&mut ta, 64).expect("A 建链");
        m.register_chain(&a, &ta).expect("A 登记");
        let ta_hashes: Vec<ChainHash> = m
            .match_prefix(&a)
            .blocks
            .iter()
            .map(|b| b.chain)
            .collect();
        let tail_a = *ta_hashes.last().expect("A 尾");
        assert!(m.slot_refs(m.bound_slot(tail_a).expect("绑定")) > 1);

        // 活跃会话还持有 ta：插入 B 触发容量收口，不能摘 A 的树条目。
        let b: Vec<u32> = (1000..1064).collect();
        let mut tb = Vec::new();
        m.ensure_for_len(&mut tb, 64).expect("B 建链");
        m.register_chain(&b, &tb).expect("B 登记");
        assert!(
            m.locate(tail_a).is_some(),
            "refs>1 的活跃叶不得被容量 trim 摘掉"
        );
        assert!(m.tree_len() > 2, "受保护时允许暂时超过 cap，不能删活资产");

        // 会话放手（refs 降到 1）后，再写 C 才会按最老叶淘汰 A。
        m.release_table(&mut ta).expect("A 归还");
        let c: Vec<u32> = (2000..2064).collect();
        let mut tc = Vec::new();
        m.ensure_for_len(&mut tc, 64).expect("C 建链");
        m.register_chain(&c, &tc).expect("C 登记");
        assert!(
            m.locate(tail_a).is_none(),
            "refs 归 1 后，最老的 A 尾应可被正常淘汰"
        );
    }

}
