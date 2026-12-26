//! GDN(线性注意力)状态账(`StateStore`)—— 与 `KvStore` **平级独立**(裁决②)。
//!
//! 结构性差异(设计卷 §3.1 表):几何 = 每层 4 块(conv×3 + rec)、**一格一会话**、
//! **不可内容哈希**(依赖 hidden/递推)⇒ 只能按块边界(`SnapKey`)标识。
//!
//! 本刀(S1)落**账与生命周期语义**:
//! - **行(row)= 活跃 turn 借还**(S2b 的目标语义,先在账上成立):
//!   `borrow_row(owner)` 拿行 → 用毕 `return_row(row, Some(snap))` **落快照后还格**;
//! - 快照 = 可驱逐资产(所在层由 `Tier` 记账;下沉 host/盘是 S2 的搬运活);
//! - 行数上限 = `gdn_slots`(**并发 turn 天花板**,不是"能挂多少会话")。

use std::collections::{BTreeMap, BTreeSet};

mod ops;
pub(crate) mod plan;
mod snap_layout;
mod store;

pub use ops::{SnapAssetDrop, SnapDropOutcome};
pub use plan::SnapPlanCfg;
pub use store::SnapshotStore;
pub use ops::{SnapOffloadBegin, SnapOnloadBegin};
pub(crate) use ops::{SnapRelease, TurnSnapRelease};

use crate::utils::error::{StoreError, StoreResult};
use crate::utils::id::SnapKey;
use crate::policy::{EvictCandidate, ResourceDomain};
use crate::tier::{Owner, Tier};

/// **快照只读视图**（一次取齐 tier/durability/holder/层在场，减少 engine 逐项查询）。
#[derive(Clone, Copy, Debug, Default)]
pub struct SnapshotView {
    /// 当前层账（None = 不在账）。
    pub tier: Option<Tier>,
    /// 耐久档（None = 不在账）。
    pub durability: Option<SnapDurability>,
    /// holder 数（不在账 = 0）。
    pub holder_count: usize,
    /// 是否有任意 turn holder。
    pub has_any_turn_holder: bool,
    /// 宿主层是否有内容。
    pub host_present: bool,
    /// 盘层是否有文件。
    pub disk_present: bool,
    /// 归属会话（0 = 无）。
    pub session: u64,
    /// 边界深度（块号；0 = 未知）。
    pub depth: usize,
    /// 快照字节（不在账 = 0）。
    pub bytes: usize,
}

/// 快照的**生命周期 holder**（2026-12-02 A0）。
///
/// `SnapKey` 是内容身份，可跨会话/跨 turn 共享；因此“谁还需要这份内容”
/// 不能再用单个 `session` 字段表达。A0 只建立账；A1 起由 engine 在
/// capture/carry/reconcile 时增删 holder。
///
/// - [`Session`](Self::Session)：会话级软引用（可下沉 Host/Disk）。
/// - [`Turn`](Self::Turn)：活跃 turn 的恢复点/捕获目标，硬 pin。
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SnapHolder {
    /// 会话级引用。
    Session(u64),
    /// 活跃 turn 级引用（`last_snap` / capture 目标）。
    Turn(u64),
}

impl SnapHolder {
    /// holder 归属的会话（Turn = `None`）。
    pub(crate) fn session(self) -> Option<u64> {
        match self {
            SnapHolder::Session(s) => Some(s),
            SnapHolder::Turn(_) => None,
        }
    }

    /// 软 holder（可下沉 Host/Disk；单个时 force-drop 可整体失效）。
    pub(crate) fn is_soft(self) -> bool {
        matches!(self, SnapHolder::Session(_))
    }
}

/// 快照账。
#[derive(Clone, Debug)]
struct SnapEntry {
    tier: Tier,
    bytes: usize,
    last_use: u64,
    /// 重要性档(引擎给的事实;政策在 `plan_snap_offload`)
    durability: SnapDurability,
    /// **会话归属**(0 = 无归属;仅报告/旧策略使用；生命周期看 `holders`)。
    session: u64,
    /// **边界块号**(同会话内深度大者先逐 —— 末端优先,保留前缀)。
    depth: usize,
    /// **持久快照角色**(Tail / History；2026-11-18 v4；不是 pin)。
    /// `Transient` 不进本字段 —— 由 `durability` 表达。
    role: SnapRole,
    /// **生命周期引用集合**（A0：只记账，不参与淘汰）。
    holders: BTreeSet<SnapHolder>,
    /// **每个 holder 的最近使用时间**（B4；共享快照温度 = max）。
    holder_use: BTreeMap<SnapHolder, u64>,
    /// 登记代数（同键重拍/换层时递增；诊断/后续 lease 用）。
    generation: u64,
}

/// 快照的重要性档(2026-10-19;§9.1(6)a 轮内页边界快照的配套)。
///
/// 事实面:块边界快照有两类来源 —— **前缀段**(prompt 的页边界,内容跨会话
/// 可共享)与**生成段**(解码相位逐页边界,链一往前就只剩"更短前缀"这点价值)。
/// store 据此定政策:
///
/// | 档 | 逐出时 | 理由 |
/// |---|---|---|
/// | [`Durable`](Self::Durable) | 可下沉宿主(占宿主带宽) | 跨会话共享前缀靠它 |
/// | [`Transient`](Self::Transient) | **丢** | 下沉一条 159 MiB ≈ **50 ms**(实测),
///   而生成段每 32 tok 就出一条 ⇒ 全下沉 = 每 token 5 MiB 级 PCIe 流量,不可承受 |
///
/// ⚠️ 不变量:**最新的一条必须留在设备**(调用方每拍必取槽;LRU 保证最新最热 ⇒
/// 逐出的总是最旧的 ⇒ 链头那条在看)。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SnapDurability {
    /// 前缀段边界(长期价值;可下沉)
    Durable,
    /// 生成段边界(随链推进即被取代;逐出即丢)
    Transient,
}

/// 快照的**持久角色**（2026-11-18 v4；不是 pin，是淘汰顺序）。
///
/// 淘汰顺序（小 = 先走）：
/// 1. `History` —— 尾部窗口之前的均匀历史点；
/// 2. `Tail` —— 最近 `snap_tail_keep` 张连续尾快照；
/// 3. `Fork` —— **分叉锚点**（2026-12-03）：树上一个节点有 ≥2 个 child
///    的边界。它是分支复用的**唯一入口**（换尾 / 回缩 / 分支追问），
///    密度选点不许把它挤出，淘汰序排在最后。
///
/// `Transient` 不再作为 role：生成段 rollback 由
/// [`SnapDurability::Transient`] 表达，逐出即丢且不计入会话配额。
///
/// 任何角色都**不是永久保留**：空间不足时 Fork / Tail 也会被逐出 —— 否则
/// 就是资源泄漏。保护面只应包含“当前正在使用”的 key（active turn / capture 目标）。
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum SnapRole {
    /// 尾部窗口之前的均匀历史点（优先淘汰）。
    History,
    /// 最近尾部连续快照（最后淘汰，但可淘汰）。
    Tail,
    /// **分叉锚点**（树上 `children >= 2` 的边界；最后淘汰）。
    Fork,
}

impl SnapRole {}

/// **快照准入策略**（2026-11-18 v4；纯账，不搬内容）。
///
/// 目的：不是每个边界都值得占一格 159 MiB。真正决定“要不要拍”的是
/// **角色 + 会话资产上限**，而不是设备的 LRU 偶然性。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct SnapAdmitPolicy {
    /// 每会话持久快照上限（Tail + History；只数**非 Transient** 条目；
    /// 0 = 不限 = 旧行为）。
    pub session_cap: usize,
    /// **单会话 GPU 驻留持久快照上限**（Tail + History；只数非 Transient；
    /// 0 = 不额外限制）。超出时优先淘汰该会话 GPU 上最密的 History 内部点，
    /// History 空后才动最老 Tail。
    pub session_device_cap: usize,
}

/// **准入结果**(引擎据此决定是否 `snap_ensure_slot` / 拷贝 159 MiB)。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SnapAdmit {
    /// 直接新增(占一格)。
    Add,
    /// 同键已在账:只触达/升级角色,不占新格。
    Touch,
    /// 先淘汰 `victim` 再新增(总数不变;引擎负责释放设备槽/宿主/盘副本)。
    Replace(SnapKey),
    /// 不值得占格:**不拷贝、不选槽**。
    Skip(SnapSkip),
}

/// 准入跳过的原因(可观测;不是静默失败)。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SnapSkip {
    /// 会话已满，且没有未保护的 victim 可替换。
    SessionFull,
    /// 单会话 GPU 上限已满，且没有未保护的 GPU victim 可替换。
    SessionDeviceFull,
}

/// GDN 状态账。
#[derive(Debug)]
pub struct StateStore {
    rows_total: usize,
    rows_free: BTreeSet<usize>,
    /// 行 → 归属(turn/session/system;报告面 P1-5)
    row_owners: BTreeMap<usize, Owner>,
    row_bytes: usize,
    snaps: BTreeMap<SnapKey, SnapEntry>,
    tick: u64,
    hits: u64,
    misses: u64,
}

#[allow(dead_code)] // low-level test/internal API
/// **capture 路径的快照准入**（store 唯一决策）：常规优先保留受保护锚点；
/// 但 Durable 新边界在单会话 GPU 上限/总上限已满且唯一候选正好是受保护旧尾时，
/// 不能永久 Skip（旧 bug：100K 续写快照停在第一张，TTFT 31s）—— 不带保护面重试
/// 一次让旧尾走 Replace（engine 的 displace 优先下沉 Host，失败才丢），保证新 Tail 推进。
pub fn admit_snap_for_capture(
    state: &StateStore,
    session: u64,
    key: SnapKey,
    durability: SnapDurability,
    policy: SnapAdmitPolicy,
    protect: &[SnapKey],
) -> SnapAdmit {
    let mut admit = state.admit_snap(session, key, durability, policy, protect);
    if matches!(admit, SnapAdmit::Skip(_))
        && durability == SnapDurability::Durable
        && !protect.is_empty()
    {
        let retry = state.admit_snap(session, key, durability, policy, &[]);
        if matches!(retry, SnapAdmit::Replace(_)) {
            owl_shared::log_info!(
                "snap",
                "快照准入：受保护尾快照让位以推进新边界 key={key:?}（旧快照按策略下沉/替换）"
            );
            admit = retry;
        }
    }
    admit
}

impl StateStore {
    /// 构造。`rows_total` = `gdn_slots`;`row_bytes` = 每会话全 48 层的行合计
    /// (27B 实测 ≈162MB)。
    pub fn new(rows_total: usize, row_bytes: usize) -> Self {
        Self {
            rows_total,
            rows_free: (0..rows_total).collect(),
            row_owners: BTreeMap::new(),
            row_bytes,
            snaps: BTreeMap::new(),
            tick: 0,
            hits: 0,
            misses: 0,
        }
    }

    /// 每行字节(预算/报告用)。
    pub fn row_bytes(&self) -> usize {
        self.row_bytes
    }

    /// 行总数(= 并发 turn 天花板)。
    pub fn rows_total(&self) -> usize {
        self.rows_total
    }

    /// 借行(**活跃 turn 起**)——耗尽 = 响亮拒;调用方应先查 `rows_free()`。
    ///
    /// `owner` = 行归属（正常 = `Owner::Turn(turn)`）；报告面据此按 turn 归因。
    pub fn borrow_row(&mut self, owner: Owner) -> StoreResult<usize> {
        // 一个 owner 至多一行：`release_row_of` 只释放第一行，重复借行
        // 会让第二行永久占格（直到进程重启）。
        if self.row_owners.values().any(|o| *o == owner) {
            return Err(StoreError::Invariant(format!(
                "owner {} 已占一行，不能重复借行",
                owner.label()
            )));
        }
        let row =
            *self.rows_free.iter().next().ok_or_else(|| {
                StoreError::Exhausted(format!("GDN 行耗尽({} 行)", self.rows_total))
            })?;
        self.rows_free.remove(&row);
        self.row_owners.insert(row, owner);
        Ok(row)
    }

    /// 还行(**活跃 turn 止**;`snap = Some` 时先把状态登记为快照)。
    ///
    /// 这正是设计卷 §2.3 的改造点:idle 会话只留快照(可驱逐/可下沉),
    /// **不再占行** —— 于是"能挂多少会话"与"能并发几个 turn"解耦。
    pub fn return_row(&mut self, row: usize, snap: Option<SnapKey>) -> StoreResult<()> {
        if row >= self.rows_total {
            return Err(StoreError::Invariant(format!(
                "行号 {row} 越界(共 {})",
                self.rows_total
            )));
        }
        if !self.rows_free.insert(row) {
            return Err(StoreError::Invariant(format!("行 {row} 重复归还")));
        }
        self.row_owners.remove(&row);
        if let Some(k) = snap {
            // **同键重拍不得覆盖既有归属/角色**：行归还快照是 Tail 尾锚点，
            // 但若该键此前已被某会话登记，`session`/`depth` 必须保留。
            self.register_snap_owned_role(
                k,
                self.row_bytes,
                Tier::Gpu,
                SnapDurability::Durable,
                crate::policy::NO_SESSION,
                0,
                SnapRole::Tail,
            );
        }
        Ok(())
    }

    /// **按归属还一行**（turn 终局单一围栏用；幂等）。
    ///
    /// 找不到该 owner 的行 = `Ok(None)`（已还/从未借）；同一 owner 至多一行。
    pub(crate) fn release_row_of(&mut self, owner: Owner) -> StoreResult<Option<usize>> {
        let row = self
            .row_owners
            .iter()
            .find(|(_, o)| **o == owner)
            .map(|(r, _)| *r);
        match row {
            Some(row) => {
                self.return_row(row, None)?;
                Ok(Some(row))
            }
            None => Ok(None),
        }
    }

    /// 空闲行数。
    pub fn rows_free(&self) -> usize {
        self.rows_free.len()
    }

    /// 行归属(报告面;P1-5)。
    pub fn row_owner(&self, row: usize) -> Option<Owner> {
        self.row_owners.get(&row).copied()
    }

    /// 当前所有在借行的 `(row, owner)`（报告/对账口）。
    pub fn row_owners(&self) -> impl Iterator<Item = (usize, Owner)> + '_ {
        self.row_owners.iter().map(|(row, owner)| (*row, *owner))
    }

    /// **登记快照**(S2:引擎每次 `capture_snap` 后调用;幂等 —— 已存在则只触达)。
    ///
    /// `bytes` = 一条快照的全量字节(Σ 层×quad 行宽);`tier` 由调用方给
    /// (新拍的必在设备层);`durability` = 重要性档(见 [`SnapDurability`])。
    pub fn register_snap(
        &mut self,
        key: SnapKey,
        bytes: usize,
        tier: Tier,
        durability: SnapDurability,
    ) {
        self.register_snap_owned(key, bytes, tier, durability, crate::policy::NO_SESSION, 0);
    }

    /// **带会话归属的登记**(2026-10-19 会话感知淘汰):`session` = 该快照属于谁,
    /// `depth` = 边界块号(同会话内**深者先逐**,保留链头前缀)。
    pub fn register_snap_owned(
        &mut self,
        key: SnapKey,
        bytes: usize,
        tier: Tier,
        durability: SnapDurability,
        session: u64,
        depth: usize,
    ) {
        // 旧入口（测试/旁路）：持久快照默认 History；Tail 由 capture/return_row
        // 显式给。Transient 只由 durability 表达。
        self.register_snap_owned_role(
            key,
            bytes,
            tier,
            durability,
            session,
            depth,
            SnapRole::History,
        );
    }

    /// **带角色的登记**（2026-11-18 v4）：capture 路径用它标 Tail/History。
    ///
    /// **角色以最新布局为准**：同键重拍时允许 `Tail → History` 降级 ——
    /// 会话增长后旧的尾快照会变成中段历史点，布局重算会重新分类。
    ///
    /// 唯一例外：**`Transient` 不覆盖持久条目**。生成段 rollback 边界若与
    /// 之前 Durable 的锚点同键，重拍不能把锚点降成“逐出即丢”。
    // 结构性豁免：快照登记是一次性落账 API，参数即字段。
    #[allow(clippy::too_many_arguments)]
    pub fn register_snap_owned_role(
        &mut self,
        key: SnapKey,
        bytes: usize,
        tier: Tier,
        durability: SnapDurability,
        session: u64,
        depth: usize,
        role: SnapRole,
    ) {
        let holder = (session != crate::policy::NO_SESSION).then_some(SnapHolder::Session(session));
        self.register_snap_entry(key, bytes, tier, durability, session, depth, role, holder);
    }

    #[allow(clippy::too_many_arguments)]
    fn register_snap_entry(
        &mut self,
        key: SnapKey,
        bytes: usize,
        tier: Tier,
        durability: SnapDurability,
        session: u64,
        depth: usize,
        role: SnapRole,
        holder: Option<SnapHolder>,
    ) {
        self.tick += 1;
        let tick = self.tick;
        match self.snaps.get_mut(&key) {
            Some(e) => {
                e.last_use = tick;
                e.tier = tier;
                e.bytes = bytes;
                if let Some(h) = holder {
                    e.holders.insert(h);
                    e.holder_use.insert(h, tick);
                }
                // 角色以最新布局为准；`Transient` 不覆盖持久条目（见方法文档）。
                if durability != SnapDurability::Transient {
                    e.role = role;
                    e.durability = durability;
                } else if e.durability == SnapDurability::Transient {
                    e.durability = durability;
                    e.role = role;
                }
                if session != crate::policy::NO_SESSION {
                    e.session = session;
                }
                if depth != 0 {
                    e.depth = depth;
                }
                e.generation = e.generation.saturating_add(1);
            }
            None => {
                let mut holders = BTreeSet::new();
                let mut holder_use = BTreeMap::new();
                if let Some(h) = holder {
                    holders.insert(h);
                    holder_use.insert(h, tick);
                }
                self.snaps.insert(
                    key,
                    SnapEntry {
                        tier,
                        bytes,
                        last_use: tick,
                        durability,
                        session,
                        depth,
                        role,
                        holders,
                        holder_use,
                        generation: 0,
                    },
                );
            }
        }
    }

    /// 一条快照的持久角色（不在账 = `None`；Transient 也有占位 role=History，
    /// 但调用方应先看 [`Self::snap_durability`]）。
    pub(crate) fn snap_role(&self, key: SnapKey) -> Option<SnapRole> {
        self.snaps.get(&key).map(|s| s.role)
    }

    /// **本会话的非 Transient 资产计数**。
    ///
    /// Transient 是生成段 rollback 快照（设备槽内自限、逐出零成本），
    /// 不计入会话资产上限 —— 否则一次长 decode 的页边界会把持久配额吃光。
    fn session_live(&self, session: u64) -> usize {
        self.snaps
            .values()
            .filter(|e| {
                e.holders.iter().any(|h| h.session() == Some(session))
                    && e.durability != SnapDurability::Transient
            })
            .count()
    }

    /// **快照准入（纯账；2026-11-18 v4）**。
    ///
    /// 规则（与设计 v4 对齐）：
    /// 1. 同键 ⇒ `Touch`（不占新格；角色由 `register_snap_owned_role` 更新）；
    /// 2. `Transient` / 无会话归属 ⇒ `Add`（rollback 正确性优先，旧行为不变）；
    /// 3. `session_cap = 0` ⇒ `Add`（旧行为，不启用 per-session 上限）；
    /// 4. 还有空位 ⇒ `Add`；
    /// 5. 满了 ⇒ 先选 `History` victim，History 空后才动 `Tail`；
    ///    History 内部按**局部密度**（相邻边界 gap 之和最小）从密集处淘汰，
    ///    首尾端点保留；少于 3 个 History 时回退到最老 History；
    ///    Tail 仍按边界深度（最老先走）。
    ///
    /// ⚠️ **不是 pin**：Tail 只是最晚被选；受保护 key 不选。
    pub fn admit_snap(
        &self,
        session: u64,
        key: SnapKey,
        durability: SnapDurability,
        policy: SnapAdmitPolicy,
        protect: &[SnapKey],
    ) -> SnapAdmit {
        if self.snaps.contains_key(&key) {
            return SnapAdmit::Touch;
        }
        if session == crate::policy::NO_SESSION
            || durability == SnapDurability::Transient
            || policy.session_cap == 0
        {
            return SnapAdmit::Add;
        }
        // **单会话 GPU 子集护栏**：先于总上限检查。新快照从 GPU 起拍；
        // 若该会话持久快照在 GPU 上已达上限，必须在 GPU 内腾一格。
        if policy.session_device_cap > 0
            && self.session_live_in_tier(session, Tier::Gpu) >= policy.session_device_cap
        {
            let victim = self
                .uniform_history_victim(session, protect, Some(Tier::Gpu))
                .or_else(|| {
                    self.oldest_role_victim(session, SnapRole::History, protect, Some(Tier::Gpu))
                })
                .or_else(|| {
                    self.oldest_role_victim(session, SnapRole::Tail, protect, Some(Tier::Gpu))
                })
                .or_else(|| {
                    self.oldest_role_victim(session, SnapRole::Fork, protect, Some(Tier::Gpu))
                });
            return match victim {
                Some(k) => SnapAdmit::Replace(k),
                None => SnapAdmit::Skip(SnapSkip::SessionDeviceFull),
            };
        }
        if self.session_live(session) < policy.session_cap {
            return SnapAdmit::Add;
        }
        // 需要替换：本会话、非 Transient、未被保护。
        //
        // **History 的淘汰顺序 = 局部密度优先**（2026-11-25 用户口径）：
        // 把 History 按 token 边界排序，优先删“左右邻居间隔之和最小”的内部点
        // ⇒ 从密集处削，尽量让剩余历史点保持均匀；首尾端点保留（它们是
        // 均匀布局的锚点）。History 为空后才动 Tail，Tail 仍从最老 depth 开始。
        let victim = self
            .uniform_history_victim(session, protect, None)
            .or_else(|| self.oldest_role_victim(session, SnapRole::History, protect, None))
            .or_else(|| self.oldest_role_victim(session, SnapRole::Tail, protect, None))
            .or_else(|| self.oldest_role_victim(session, SnapRole::Fork, protect, None));
        match victim {
            Some(k) => SnapAdmit::Replace(k),
            None => SnapAdmit::Skip(SnapSkip::SessionFull),
        }
    }

    /// 本会话在指定层的非 Transient 持久快照数。
    fn session_live_in_tier(&self, session: u64, tier: Tier) -> usize {
        self.snaps
            .values()
            .filter(|e| {
                e.holders.iter().any(|h| h.session() == Some(session))
                    && e.tier == tier
                    && e.durability != SnapDurability::Transient
            })
            .count()
    }

    /// 同角色/同层的回退 victim（History 按最老 last_use；Tail 按最老 depth）。
    fn oldest_role_victim(
        &self,
        session: u64,
        role: SnapRole,
        protect: &[SnapKey],
        tier: Option<Tier>,
    ) -> Option<SnapKey> {
        self.snaps
            .iter()
            .filter(|(k, e)| {
                e.holders.iter().all(|h| h.session() == Some(session))
                    && e.role == role
                    && e.durability != SnapDurability::Transient
                    && tier.is_none_or(|t| e.tier == t)
                    && !protect.contains(k)
            })
            .min_by_key(|(_, e)| match role {
                SnapRole::History => (e.last_use, e.depth as u64),
                SnapRole::Tail | SnapRole::Fork => (e.depth as u64, e.last_use),
            })
            .map(|(k, _)| *k)
    }

    /// **History 的均匀性 victim**：在内部点中选左右间隔和最小者。
    ///
    /// 端点不参与（保留前缀/尾段的锚）；少于 3 个 History 时返回 `None`，
    /// 由调用方回退到最老 History。`depth` = token 边界偏移，同会话内可比。
    fn uniform_history_victim(
        &self,
        session: u64,
        protect: &[SnapKey],
        tier: Option<Tier>,
    ) -> Option<SnapKey> {
        let mut hist: Vec<(SnapKey, usize, u64)> = self
            .snaps
            .iter()
            .filter(|(k, e)| {
                e.holders.iter().all(|h| h.session() == Some(session))
                    && e.role == SnapRole::History
                    && e.durability != SnapDurability::Transient
                    && tier.is_none_or(|t| e.tier == t)
                    && !protect.contains(k)
            })
            .map(|(k, e)| (*k, e.depth, e.last_use))
            .collect();
        if hist.len() < 3 {
            return None;
        }
        hist.sort_unstable_by_key(|(_, depth, _)| *depth);
        let mut best: Option<(u128, u128, u64, usize, SnapKey)> = None;
        for i in 1..hist.len() - 1 {
            let left = hist[i].1.saturating_sub(hist[i - 1].1) as u128;
            let right = hist[i + 1].1.saturating_sub(hist[i].1) as u128;
            let key = (
                left + right,
                left.max(right),
                hist[i].2,
                hist[i].1,
                hist[i].0,
            );
            let better = match best {
                None => true,
                // 和最小 = 最密集；平手取单侧最大 gap 较小者，再取更老 last_use。
                Some((sum, max_side, last_use, depth, _)) => {
                    key.0 < sum
                        || (key.0 == sum
                            && (key.1 < max_side
                                || (key.1 == max_side
                                    && (key.2 < last_use || (key.2 == last_use && key.3 < depth)))))
                }
            };
            if better {
                best = Some(key);
            }
        }
        best.map(|(_, _, _, _, k)| k)
    }

    /// **只重分类，不搬内容**：布局重算后把同键条目从 Tail 降为 History
    /// 或反向升级。重分类不改 `last_use`（不是一次“使用”）。
    ///
    /// - 不存在 = `false`（已被逐出是正常事件，不是错误）；
    /// - 重分类只写持久条目；Transient 的升级走 [`Self::promote_snap_durable`]。
    pub fn reclassify_snap(&mut self, key: SnapKey, role: SnapRole) -> bool {
        match self.snaps.get_mut(&key) {
            Some(e) if e.durability != SnapDurability::Transient => {
                e.role = role;
                true
            }
            _ => false,
        }
    }

    /// **中断锚点升级**（Transient → Durable；G7 的唯一入口）。
    ///
    /// 场景：客户端在**页中途**断开（`fed` 不是页边界）。那一刻 GDN 态在
    /// `fed`，而上一个完整页边界 `at < fed` 的状态已经过去 —— 不能重拍，
    /// 但生成段在 `at` 处往往已有一张 `Transient` 快照（decode 逐页边界拍的）。
    /// 那张快照的内容恰好就是“这一轮算完、下一轮要复用”的前缀。
    ///
    /// 正常重分类会**拒绕** Transient（防止把回滚边界升成资产）；中断是例外：
    /// 真请求确实结束了，这一段 KV 不再会被取代。
    ///
    /// - 键不在账 = `false`（已被逐出）；
    /// - 已是 Durable = 只改角色，`true`。
    pub fn promote_snap_durable(&mut self, key: SnapKey, role: SnapRole) -> bool {
        match self.snaps.get_mut(&key) {
            Some(e) => {
                e.durability = SnapDurability::Durable;
                e.role = role;
                true
            }
            None => false,
        }
    }

    /// **重分类纯查询**：键是否可重分类（在账且非 Transient）。
    ///
    /// 与 [`Self::reclassify_snap_for_session`] 的失败判据逐条同源，
    /// 但零状态变更 —— 供 `plan_*` 在提交前算出“实际可用键”。
    pub(crate) fn snap_reclassifiable(&self, key: SnapKey) -> bool {
        self.snaps
            .get(&key)
            .is_some_and(|e| e.durability != SnapDurability::Transient)
    }

    /// **重分类并登记会话 holder**（A1；carry/reconcile 单源）。
    ///
    /// 与 [`Self::reclassify_snap`] 的区别：除了改角色，还把 `Session(session)`
    /// 加入 holders。键已不在账/是 Transient = `false`（调用方清掉旧键）。
    pub fn reclassify_snap_for_session(
        &mut self,
        session: u64,
        key: SnapKey,
        role: SnapRole,
    ) -> bool {
        self.reclassify_snap_for_holder(
            key,
            role,
            (session != crate::policy::NO_SESSION).then_some(SnapHolder::Session(session)),
        )
    }

    fn reclassify_snap_for_holder(
        &mut self,
        key: SnapKey,
        role: SnapRole,
        holder: Option<SnapHolder>,
    ) -> bool {
        self.tick += 1;
        let tick = self.tick;
        let Some(e) = self.snaps.get_mut(&key) else {
            return false;
        };
        if e.durability == SnapDurability::Transient {
            return false;
        }
        e.role = role;
        if let Some(h) = holder {
            e.holders.insert(h);
            e.holder_use.insert(h, tick);
            e.last_use = e.holder_use.values().copied().max().unwrap_or(tick);
        }
        true
    }

    /// **会话关闭：释放该会话的 holder**（A1）。
    ///
    /// - 仍有别的 holder ⇒ 内容/角色保留，只换报告主归属；
    /// - 最后一个 holder 移除 ⇒ 无主 + History（Transient 保持 Transient）；
    /// - 不再用 `e.session == session` 作为归属判据。
    ///
    /// 返回实际移除 holder 的条目数。
    pub(crate) fn detach_session(&mut self, session: u64) -> usize {
        let mut n = 0usize;
        for e in self.snaps.values_mut() {
            let before = e.holders.len();
            e.holders.retain(|h| h.session() != Some(session));
            e.holder_use.retain(|h, _| h.session() != Some(session));
            if e.holders.len() == before {
                continue;
            }
            e.last_use = e.holder_use.values().copied().max().unwrap_or(0);
            n += 1;
            if e.session == session {
                e.session = e
                    .holders
                    .iter()
                    .find_map(|h| h.session())
                    .unwrap_or(crate::policy::NO_SESSION);
            }
            if e.holders.is_empty() && e.durability != SnapDurability::Transient {
                e.role = SnapRole::History;
            }
        }
        n
    }

    /// **会话归属与边界深度**(不在账 = `None`;诊断/门用)。
    pub fn snap_session(&self, key: SnapKey) -> Option<(u64, usize)> {
        self.snaps.get(&key).map(|s| (s.session, s.depth))
    }

    /// **某会话最深的持久快照边界**（token offset 由调用方按 page 折算）。
    ///
    /// 与 `AgentSession::persistent_snap_at` 的区别：后者只看**布局键**
    /// (`msg_snap_keys`/tail)，生成段/turn 末布局重算会丢掉未入布局的 Tail；
    /// 但状态账里仍可能有可组合的 History 快照。ABA 场景中 B 进场时，
    /// A 的 Tail 已被布局重算丢弃，若这里也报 None，配对协调器会把 A 的
    /// KV 整条删掉 —— 实际 History 快照还在，A 本可复用。
    pub fn session_persistent_snap_at(&self, session: u64) -> Option<(usize, SnapKey)> {
        self.snaps
            .iter()
            .filter(|(k, s)| {
                s.holders.iter().any(|h| h.session() == Some(session))
                    && s.durability != SnapDurability::Transient
                    && self.locate(**k).is_some()
            })
            .max_by_key(|(_, s)| s.depth)
            .map(|(k, s)| (s.depth, *k))
    }

    /// **某会话持有的全部快照键**（配对淘汰用；含 GPU/Host/Disk 三层）。
    ///
    /// A1 起按 holders 过滤，而不是只看报告主归属 `session`。
    pub fn session_snap_keys(&self, session: u64) -> Vec<SnapKey> {
        self.snaps
            .iter()
            .filter(|(_, s)| s.holders.iter().any(|h| h.session() == Some(session)))
            .map(|(k, _)| *k)
            .collect()
    }

    /// 一条快照的字节(不在账 = `None`)。
    pub fn snap_bytes(&self, key: SnapKey) -> Option<usize> {
        self.snaps.get(&key).map(|s| s.bytes)
    }

    /// 一条快照的重要性档(不在账 = `None`)。
    pub fn snap_durability(&self, key: SnapKey) -> Option<SnapDurability> {
        self.snaps.get(&key).map(|s| s.durability)
    }

    /// **增加一个生命周期 holder**（A0；只记账）。
    ///
    /// 返回 `true` = 新插入；`false` = 该 holder 已存在（幂等）。
    /// 不在账 = 响亮拒，避免把“登记丢失”吞成成功。
    pub(crate) fn add_snap_holder(&mut self, key: SnapKey, holder: SnapHolder) -> StoreResult<bool> {
        self.tick += 1;
        let tick = self.tick;
        let entry = self
            .snaps
            .get_mut(&key)
            .ok_or_else(|| StoreError::Unknown(format!("快照 {key:?}")))?;
        let added = entry.holders.insert(holder);
        entry.holder_use.insert(holder, tick);
        entry.last_use = entry.holder_use.values().copied().max().unwrap_or(tick);
        Ok(added)
    }

    /// **移除一个生命周期 holder**（A0；只记账）。
    ///
    /// 返回 `true` = 实际移除；`false` = 本来就没有（幂等）。
    /// 不在账 = 响亮拒（holder 不可能指向已出账条目）。
    pub fn remove_snap_holder(&mut self, key: SnapKey, holder: SnapHolder) -> StoreResult<bool> {
        let entry = self
            .snaps
            .get_mut(&key)
            .ok_or_else(|| StoreError::Unknown(format!("快照 {key:?}")))?;
        entry.holder_use.remove(&holder);
        let removed = entry.holders.remove(&holder);
        entry.last_use = entry.holder_use.values().copied().max().unwrap_or(0);
        Ok(removed)
    }

    /// 快照的 holder 集合（只读；不在账 = `None`）。
    pub(crate) fn snap_holders(&self, key: SnapKey) -> Option<&BTreeSet<SnapHolder>> {
        self.snaps.get(&key).map(|s| &s.holders)
    }

    /// 快照的 holder 数（不在账 = `None`）。
    pub fn snap_holder_count(&self, key: SnapKey) -> Option<usize> {
        self.snaps.get(&key).map(|s| s.holders.len())
    }

    /// 是否被指定 turn 硬 pin（A3）。
    pub fn snap_has_turn_holder(&self, key: SnapKey, turn: u64) -> bool {
        self.snaps
            .get(&key)
            .is_some_and(|s| s.holders.contains(&SnapHolder::Turn(turn)))
    }

    /// 是否被任意 turn 硬 pin（A3；池内 LRU 兜底的最后一道闸）。
    pub fn snap_has_any_turn_holder(&self, key: SnapKey) -> bool {
        self.snaps
            .get(&key)
            .is_some_and(|s| s.holders.iter().any(|h| matches!(h, SnapHolder::Turn(_))))
    }

    /// 某 turn 当前持有的全部快照键（turn 终局兜底释放用）。
    pub(crate) fn turn_snap_keys(&self, turn: u64) -> Vec<SnapKey> {
        let holder = SnapHolder::Turn(turn);
        self.snaps
            .iter()
            .filter(|(_, s)| s.holders.contains(&holder))
            .map(|(k, _)| *k)
            .collect()
    }

    /// 全部快照键与层（A5 对账）。
    pub fn snapshot_tiers(&self) -> Vec<(SnapKey, Tier)> {
        self.snaps.iter().map(|(k, s)| (*k, s.tier)).collect()
    }

    /// 指定层中**不会进入全局淘汰候选**的快照数：共享（>1 holder）或任一 Turn pin。
    ///
    /// 与 [`Self::evict_candidates`] 的过滤条件同源；快照槽保护面据此留出至少
    /// 一个可腾挪槽位，避免共享快照 + 活跃 Turn pin 占满设备槽后，把最后一张
    /// 空闲/单 holder 快照也保护掉，导致新 Tail/History 捕获永久被跳过。
    pub(crate) fn snap_locked_in_tier(&self, tier: Tier) -> usize {
        self.snaps
            .values()
            .filter(|e| {
                e.tier == tier
                    && (e.holders.len() > 1
                        || e.holders
                            .iter()
                            .any(|h| matches!(h, SnapHolder::Turn(_))))
            })
            .count()
    }

    /// 是否被两个及以上 holder 共享（不在账 = `false`）。
    pub(crate) fn snap_is_shared(&self, key: SnapKey) -> bool {
        self.snaps.get(&key).is_some_and(|s| s.holders.len() >= 2)
    }

    /// `Sink::Drop` 是否允许：无主，或仅有一个软 holder（Session）。
    ///
    /// 单个软 holder 是缓存引用；force-drop 后 engine 的下一次
    /// reclassify/reconcile 会清残影。Turn pin / 共享 key 永远不允许 Drop。
    pub(crate) fn snap_drop_allowed(&self, key: SnapKey) -> bool {
        self.snaps.get(&key).is_some_and(|s| {
            s.holders.is_empty() || (s.holders.len() == 1 && s.holders.iter().all(|h| h.is_soft()))
        })
    }

    /// 除 `holder` 外是否还有别的 holder（不在账 = `false`）。
    pub fn snap_has_other_holders(&self, key: SnapKey, holder: SnapHolder) -> bool {
        self.snaps
            .get(&key)
            .is_some_and(|s| s.holders.iter().any(|h| *h != holder))
    }

    /// 快照登记代数（不在账 = `None`）。
    pub fn snap_generation(&self, key: SnapKey) -> Option<u64> {
        self.snaps.get(&key).map(|s| s.generation)
    }

    /// 逐页生成段快照的条数(诊断口径:应≈设备槽数,不应无限增长)
    pub fn snaps_transient(&self) -> usize {
        self.snaps
            .values()
            .filter(|s| s.durability == SnapDurability::Transient)
            .count()
    }

    /// 按层统计(`(条数, 字节)`;报告/对账口)。
    pub fn snaps_in_tier(&self, tier: Tier) -> (usize, usize) {
        self.snaps
            .values()
            .filter(|s| s.tier == tier)
            .fold((0, 0), |(n, b), s| (n + 1, b + s.bytes))
    }

    /// 指定层 + 耐久档的快照条数（捕获选槽给 Transient 预留设备槽用）。
    pub fn snaps_in_tier_durability(&self, tier: Tier, durability: SnapDurability) -> usize {
        self.snaps
            .values()
            .filter(|s| s.tier == tier && s.durability == durability)
            .count()
    }

    /// 定位快照(probe:纯查询)。
    pub fn locate(&self, key: SnapKey) -> Option<Tier> {
        self.snaps.get(&key).map(|s| s.tier)
    }

    /// **快照键重挂**(前缀无感删除;2026-10-23):同一条快照换一个边界身份。
    ///
    /// 用途:删掉中段之后,后缀的链身份整体变了(父链哈希变)—— 但**状态内容
    /// 仍在原槽/原缓冲/原文件**(删除是"搬运记忆",不是重算)。重挂只动账,
    /// 内容零搬运;层随条目**原样跟着走**(设备/宿主/盘三层一视同仁)。
    ///
    /// 注:本方法只管**账**。内容侧的重挂由调用方分头做
    /// (`StoreCore::rekey_snap` 管宿主、engine 的盘层重挂走 plan/commit + rename、
    /// 设备槽由池按 key 重标记)—— 三者都做完才算"新身份完整在场"。
    ///
    /// 语义边界(响亮):
    /// - `old` 不在账 ⇒ `false`(调用方当"没重挂",不许猜);
    /// - `new` 已在账 ⇒ `false`(拒绝覆盖 —— 否则账与槽位/文件映射会分叉)。
    pub fn rekey_snap(&mut self, old: SnapKey, new: SnapKey) -> bool {
        if self.snaps.contains_key(&new) {
            return false;
        }
        // A1：共享 key 不能原地换身份——其他 holder 仍持有 old。
        if self.snaps.get(&old).is_some_and(|e| e.holders.len() > 1) {
            return false;
        }
        let Some(e) = self.snaps.remove(&old) else {
            return false;
        };
        self.snaps.insert(new, e);
        true
    }

    /// 触达快照(命中新鲜度)。
    pub fn touch(&mut self, key: SnapKey) {
        self.tick += 1;
        let tick = self.tick;
        if let Some(s) = self.snaps.get_mut(&key) {
            s.last_use = tick;
            for t in s.holder_use.values_mut() {
                *t = tick;
            }
        }
    }

    /// **共享快照温度**（B4）= 所有 holder 最近使用时间的最大值。
    /// 无 holder / 旧账回退到条目 `last_use`。
    pub fn snap_temperature(&self, key: SnapKey) -> Option<u64> {
        self.snaps
            .get(&key)
            .map(|s| s.holder_use.values().copied().max().unwrap_or(s.last_use))
    }

    /// 记命中/未命中(报告面)。
    pub(crate) fn note_probe(&mut self, hit: bool) {
        if hit {
            self.hits += 1;
        } else {
            self.misses += 1;
        }
    }

    /// 快照换层(下沉/回灌)。
    pub fn set_tier(&mut self, key: SnapKey, tier: Tier) -> StoreResult<()> {
        let s = self
            .snaps
            .get_mut(&key)
            .ok_or_else(|| StoreError::Unknown(format!("快照 {key:?}")))?;
        s.tier = tier;
        Ok(())
    }

    /// 驱逐候选(快照面全部可驱逐;`protect` = 点名保住)。
    pub fn evict_candidates(&self, protect: &[SnapKey]) -> Vec<EvictCandidate> {
        self.snaps
            .iter()
            // A2：共享/Turn pin 不进全局候选；单会话 holder 可由 force-drop
            // 整体失效（engine 侧布局键是软引用，缺失时按 fresh 处理）。
            // A4 再把“软 holder 可下沉 Host/Disk”拆出来。
            .filter(|(k, s)| {
                !protect.contains(k)
                    && s.holders.len() <= 1
                    && !s.holders.iter().any(|h| matches!(h, SnapHolder::Turn(_)))
            })
            .map(|(k, s)| EvictCandidate {
                domain: ResourceDomain::State,
                tier: s.tier,
                bytes: s.bytes,
                last_use: s.holder_use.values().copied().max().unwrap_or(s.last_use),
                protect_weight: 0,
                chain: None,
                snap: Some(*k),
                // 会话归属以生命周期 holder 为准（单 Session holder；无 holder
                // 才回退报告主归属）。共享/Turn pin 在上面的 filter 已排除。
                session: s
                    .holders
                    .iter()
                    .find_map(|h| h.session())
                    .unwrap_or(s.session),
                depth: s.depth,
            })
            .collect()
    }

    /// **快照换层候选**（捕获/恢复腾槽用）：允许把多会话共享但**无 Turn
    /// holder** 的 Durable 快照下沉到 Host（内容是共享缓存，不能丢，但可以
    /// 离开设备槽）。旧 `evict_candidates` 把共享 holder>1 整条排除，设备槽
    /// 只有 2 个时会被共享前缀快照占满，后续新会话 Tail/图锚点永远拍不到。
    pub(crate) fn offload_candidates(&self, protect: &[SnapKey]) -> Vec<EvictCandidate> {
        self.snaps
            .iter()
            .filter(|(k, s)| {
                !protect.contains(k)
                    && !s.holders.iter().any(|h| matches!(h, SnapHolder::Turn(_)))
            })
            .map(|(k, s)| EvictCandidate {
                domain: ResourceDomain::State,
                tier: s.tier,
                bytes: s.bytes,
                last_use: s.holder_use.values().copied().max().unwrap_or(s.last_use),
                protect_weight: 0,
                chain: None,
                snap: Some(*k),
                session: s
                    .holders
                    .iter()
                    .find_map(|h| h.session())
                    .unwrap_or(s.session),
                depth: s.depth,
            })
            .collect()
    }

    /// 回收快照（A2：仍有 holder = `Busy`，不允许单方整体出账）。
    pub fn drop_snap(&mut self, key: SnapKey) -> StoreResult<usize> {
        let s = self
            .snaps
            .get(&key)
            .ok_or_else(|| StoreError::Unknown(format!("快照 {key:?}")))?;
        if !s.holders.is_empty() {
            return Err(StoreError::Busy(format!(
                "快照 {key:?} 仍有 {} 个 holder",
                s.holders.len()
            )));
        }
        let bytes = s.bytes;
        self.snaps.remove(&key);
        Ok(bytes)
    }

    /// **缓存淘汰专用 force drop**（A2）：移除所有 holder 并返回它们。
    ///
    /// 只允许全局/分层淘汰路径使用；session 生命周期路径必须走
    /// [`Self::release_snap_holder`] 或 `StoreCore::release_snap`。
    pub(crate) fn drop_snap_force(&mut self, key: SnapKey) -> StoreResult<(usize, Vec<SnapHolder>)> {
        let s = self
            .snaps
            .remove(&key)
            .ok_or_else(|| StoreError::Unknown(format!("快照 {key:?}")))?;
        Ok((s.bytes, s.holders.into_iter().collect()))
    }

    /// **释放一个 holder**（A2）。
    ///
    /// 返回 `(是否实际移除, 剩余 holder 数)`。键不在账 = 响亮拒；
    /// holder 本来就不在 = `(false, 当前数)`，由调用方按幂等处理。
    pub(crate) fn release_snap_holder(
        &mut self,
        key: SnapKey,
        holder: SnapHolder,
    ) -> StoreResult<(bool, usize)> {
        let e = self
            .snaps
            .get_mut(&key)
            .ok_or_else(|| StoreError::Unknown(format!("快照 {key:?}")))?;
        e.holder_use.remove(&holder);
        let released = e.holders.remove(&holder);
        e.last_use = e.holder_use.values().copied().max().unwrap_or(0);
        Ok((released, e.holders.len()))
    }

    /// **释放某会话的全部 holder**（Session + 所有 Branch；B3 兼容口）。
    ///
    /// 旧 engine 的“按会话释放”语义保留：不是只摘 `Session(session)`，
    /// 还要摘该会话所有分支，否则 B3 后会话级淘汰会留下 Branch 引用。
    pub(crate) fn release_session_snap_holders(
        &mut self,
        key: SnapKey,
        session: u64,
    ) -> StoreResult<(usize, usize)> {
        let e = self
            .snaps
            .get_mut(&key)
            .ok_or_else(|| StoreError::Unknown(format!("快照 {key:?}")))?;
        let before = e.holders.len();
        e.holders.retain(|h| h.session() != Some(session));
        e.holder_use.retain(|h, _| h.session() != Some(session));
        e.last_use = e.holder_use.values().copied().max().unwrap_or(0);
        let removed = before.saturating_sub(e.holders.len());
        if e.session == session {
            e.session = e
                .holders
                .iter()
                .find_map(|h| h.session())
                .unwrap_or(crate::policy::NO_SESSION);
        }
        Ok((removed, e.holders.len()))
    }

    /// 统计(报告面)。
    pub fn stats(&self) -> StateStats {
        StateStats {
            rows_total: self.rows_total,
            rows_free: self.rows_free.len(),
            snaps: self.snaps.len(),
            snap_bytes: self.snaps.values().map(|s| s.bytes).sum(),
            snap_gpu: self.snaps_in_tier(Tier::Gpu),
            snap_host: self.snaps_in_tier(Tier::Host),
            snaps_held: self
                .snaps
                .values()
                .filter(|s| !s.holders.is_empty())
                .count(),
            snaps_shared: self.snaps.values().filter(|s| s.holders.len() >= 2).count(),
            snaps_turn_pinned: self
                .snaps
                .values()
                .filter(|s| s.holders.iter().any(|h| matches!(h, SnapHolder::Turn(_))))
                .count(),
            hits: self.hits,
            misses: self.misses,
        }
    }
}

/// `StateStore` 统计。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StateStats {
    /// 行总数。
    pub rows_total: usize,
    /// 空闲行数。
    pub rows_free: usize,
    /// 快照条数。
    pub snaps: usize,
    /// 快照字节合计。
    pub snap_bytes: usize,
    /// 设备层快照(条数, 字节)。
    pub snap_gpu: (usize, usize),
    /// 宿主层快照(条数, 字节)。
    pub snap_host: (usize, usize),
    /// 至少有一个 holder 的快照条数（A0）。
    pub snaps_held: usize,
    /// 被两个及以上 holder 共享的快照条数（A0）。
    pub snaps_shared: usize,
    /// 被任意 `Turn` holder 钉住的快照条数（A0）。
    pub snaps_turn_pinned: usize,
    /// 命中次数。
    pub hits: u64,
    /// 未命中次数。
    pub misses: u64,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::utils::id::ChainHash;

    #[test]
    fn duplicate_owner_borrow_is_loud() {
        let mut s = StateStore::new(2, 1);
        s.borrow_row(Owner::Turn(1)).expect("首行");
        let err = s
            .borrow_row(Owner::Turn(1))
            .expect_err("同一 owner 不得借两行");
        assert!(matches!(err, StoreError::Invariant(_)), "得 {err:?}");
        assert_eq!(s.rows_free(), 1, "失败不得消耗行");
    }

    #[test]
    fn return_row_snapshot_preserves_existing_owner() {
        let mut s = StateStore::new(1, 4096);
        let key = SnapKey::at_boundary(ChainHash::new(0x71));
        s.register_snap_owned(key, 4096, Tier::Gpu, SnapDurability::Durable, 7, 3);
        let row = s.borrow_row(Owner::Turn(1)).expect("借行");
        s.return_row(row, Some(key)).expect("还行并落快照");
        assert_eq!(
            s.snap_session(key),
            Some((7, 3)),
            "同键重拍必须保留既有会话归属/深度"
        );
    }

    #[test]
    fn rows_are_borrowed_per_turn_and_returned_with_snapshot() {
        let mut s = StateStore::new(2, 162 << 20);
        let r0 = s.borrow_row(Owner::Turn(1)).expect("借行");
        let r1 = s.borrow_row(Owner::Turn(2)).expect("借行");
        assert_eq!(s.row_owner(r0), Some(Owner::Turn(1)), "行归属 = turn");
        assert!(
            s.borrow_row(Owner::Turn(3)).is_err(),
            "第三行必须响亮拒(天花板)"
        );
        // turn 止:落快照 + 还行 ⇒ idle 会话不再占行
        s.return_row(r0, Some(SnapKey::at_boundary(ChainHash::new(7))))
            .expect("还行");
        assert_eq!(s.rows_free(), 1);
        assert_eq!(
            s.locate(SnapKey::at_boundary(ChainHash::new(7))),
            Some(Tier::Gpu)
        );
        assert_eq!(s.row_owner(r0), None, "还行后归属清空");
        assert_eq!(
            s.borrow_row(Owner::Turn(4)).expect("再借"),
            0,
            "还回的行号应可复用"
        );
        s.return_row(r1, None).expect("无快照也行");
        assert_eq!(s.rows_free(), 1);
    }

    /// **快照键重挂**(前缀无感删除):只动账;三个响亮拒绝各一例。
    #[test]
    fn rekey_snap_moves_account_without_copy() {
        let mut s = StateStore::new(1, 1);
        let old = SnapKey::at_boundary(ChainHash::new(1));
        let new = SnapKey::at_boundary(ChainHash::new(2));
        assert!(!s.rekey_snap(old, new), "不在账 ⇒ false(不许猜)");
        s.register_snap(old, 4096, Tier::Gpu, SnapDurability::Durable);
        assert!(s.rekey_snap(old, new), "设备层在账 ⇒ 重挂");
        assert_eq!(s.locate(old), None, "旧键必须消失");
        assert_eq!(s.locate(new), Some(Tier::Gpu), "新键拿同一份账");
        assert_eq!(s.snap_bytes(new), Some(4096), "字节随账走");
        // 目标已存在 ⇒ 不许覆盖(账与槽位映射会分叉)
        let third = SnapKey::at_boundary(ChainHash::new(3));
        s.register_snap(third, 1, Tier::Gpu, SnapDurability::Durable);
        assert!(!s.rekey_snap(third, new), "目标已在账 ⇒ false");
        // 宿主/盘层也重挂(内容侧由 `StoreCore::rekey_snap` / 盘层 plan+commit 负责)
        let host = SnapKey::at_boundary(ChainHash::new(4));
        s.register_snap(host, 1, Tier::Host, SnapDurability::Durable);
        let host_new = SnapKey::at_boundary(ChainHash::new(5));
        assert!(s.rekey_snap(host, host_new), "宿主层在账 ⇒ 重挂");
        assert_eq!(s.locate(host_new), Some(Tier::Host), "层随账走");
        // 盘层同理
        let disk = SnapKey::at_boundary(ChainHash::new(6));
        s.register_snap(disk, 1, Tier::Disk, SnapDurability::Durable);
        assert!(s.rekey_snap(disk, SnapKey::at_boundary(ChainHash::new(7))));
        assert_eq!(
            s.locate(SnapKey::at_boundary(ChainHash::new(7))),
            Some(Tier::Disk)
        );
    }

    #[test]
    fn double_return_is_loud() {
        let mut s = StateStore::new(1, 1);
        let r = s.borrow_row(Owner::System).expect("借行");
        s.return_row(r, None).expect("还行");
        assert!(matches!(
            s.return_row(r, None),
            Err(StoreError::Invariant(_))
        ));
    }

    #[test]
    fn snaps_are_evictable_but_protect_wins() {
        let mut s = StateStore::new(1, 1024);
        let k = SnapKey::at_boundary(ChainHash::new(3));
        let r = s.borrow_row(Owner::System).expect("借行");
        s.return_row(r, Some(k)).expect("落快照");
        assert!(s.evict_candidates(&[k]).is_empty(), "点名保住");
        assert_eq!(s.evict_candidates(&[]).len(), 1);
    }

    fn put(s: &mut StateStore, session: u64, n: u64, role: SnapRole) -> SnapKey {
        let key = SnapKey::at_boundary(ChainHash::new(n));
        s.register_snap_owned_role(
            key,
            1024,
            Tier::Gpu,
            SnapDurability::Durable,
            session,
            n as usize,
            role,
        );
        key
    }

    fn put_transient(s: &mut StateStore, session: u64, n: u64) -> SnapKey {
        let key = SnapKey::at_boundary(ChainHash::new(n));
        s.register_snap_owned_role(
            key,
            1024,
            Tier::Gpu,
            SnapDurability::Transient,
            session,
            n as usize,
            SnapRole::History,
        );
        key
    }

    /// **G7：中断锚点可以升级 Transient → Durable**（且只有这一条路）。
    ///
    /// 页中途断开时最后一个完整页边界的状态已过去、不能重拍，但生成段
    /// 在那里往往留了一张 `Transient` 快照。旧行为用 `reclassify_*` 升它，
    /// 而 reclassify 对 Transient 恒拒 ⇒ “保护已有边界”实际什么也没保。
    #[test]
    fn abort_promotes_transient_to_durable_but_reclassify_does_not() {
        let mut s = StateStore::new(1, 1024);
        let t = put_transient(&mut s, 7, 100);
        // 常规重分类：拒（回滚边界不得被当成资产）。
        assert!(!s.reclassify_snap(t, SnapRole::Tail));
        assert!(!s.reclassify_snap_for_session(7, t, SnapRole::Tail));
        assert_eq!(s.snap_durability(t), Some(SnapDurability::Transient));
        // 中断专用升级：Transient → Durable + Tail。
        assert!(s.promote_snap_durable(t, SnapRole::Tail));
        assert_eq!(s.snap_durability(t), Some(SnapDurability::Durable));
        assert_eq!(s.snap_role(t), Some(SnapRole::Tail));
        // 升级后它就是会话资产（计入 session_live）。
        assert_eq!(s.session_live(7), 1, "升级后必须计入会话资产");
        // 已持久条目再升级 = 只改角色，不是错误。
        assert!(s.promote_snap_durable(t, SnapRole::Fork));
        assert_eq!(s.snap_role(t), Some(SnapRole::Fork));
        // 不在账 = false（已被逐出，无锚点可救），不许静默假装成功。
        let gone = SnapKey::at_boundary(ChainHash::new(999));
        assert!(!s.promote_snap_durable(gone, SnapRole::Tail));
    }

    fn policy(cap: usize) -> SnapAdmitPolicy {
        SnapAdmitPolicy {
            session_cap: cap,
            session_device_cap: 0,
        }
    }

    fn policy_device(cap: usize, device_cap: usize) -> SnapAdmitPolicy {
        SnapAdmitPolicy {
            session_cap: cap,
            session_device_cap: device_cap,
        }
    }

    /// 同键重拍：角色以最新布局为准（Tail → History 可降级）；
    /// `Transient` 不能覆盖持久条目。
    #[test]
    fn recapture_reclassifies_but_transient_never_downgrades() {
        let mut s = StateStore::new(1, 1024);
        let k = SnapKey::at_boundary(ChainHash::new(0xF1));
        s.register_snap_owned_role(
            k,
            1,
            Tier::Gpu,
            SnapDurability::Durable,
            1,
            10,
            SnapRole::Tail,
        );
        assert_eq!(s.snap_role(k), Some(SnapRole::Tail));
        s.register_snap_owned_role(
            k,
            1,
            Tier::Gpu,
            SnapDurability::Durable,
            1,
            10,
            SnapRole::History,
        );
        assert_eq!(
            s.snap_role(k),
            Some(SnapRole::History),
            "会话增长后旧 tail 必须降为 History"
        );
        s.register_snap_owned_role(
            k,
            1,
            Tier::Gpu,
            SnapDurability::Durable,
            1,
            10,
            SnapRole::Tail,
        );
        assert_eq!(s.snap_role(k), Some(SnapRole::Tail), "布局可重新升级");
        s.register_snap_owned_role(
            k,
            1,
            Tier::Gpu,
            SnapDurability::Transient,
            1,
            10,
            SnapRole::History,
        );
        assert_eq!(
            s.snap_role(k),
            Some(SnapRole::Tail),
            "Transient 重拍不能把锚点降级"
        );
        assert_eq!(
            s.snap_durability(k),
            Some(SnapDurability::Durable),
            "耐久档也不能被 Transient 覆盖"
        );
    }

    /// A0：holder 账只增删引用；不改层/角色/淘汰行为。
    #[test]
    fn holder_ledger_add_remove_is_explicit_and_idempotent() {
        let mut s = StateStore::new(1, 1024);
        let key = SnapKey::at_boundary(ChainHash::new(0xA0));
        s.register_snap(key, 1024, Tier::Gpu, SnapDurability::Durable);
        assert_eq!(s.snap_holder_count(key), Some(0));
        assert!(!s.snap_is_shared(key));

        assert!(s
            .add_snap_holder(key, SnapHolder::Session(7))
            .expect("会话 holder"));
        assert!(!s
            .add_snap_holder(key, SnapHolder::Session(7))
            .expect("重复 holder 幂等"));
        assert!(s
            .add_snap_holder(key, SnapHolder::Turn(3))
            .expect("turn holder"));
        assert!(s.snap_is_shared(key), "两个不同 holder = 共享");
        assert_eq!(s.snap_holder_count(key), Some(2));
        assert!(s
            .snap_holders(key)
            .expect("在账")
            .contains(&SnapHolder::Turn(3)));

        let st = s.stats();
        assert_eq!(st.snaps_held, 1);
        assert_eq!(st.snaps_shared, 1);
        assert_eq!(st.snaps_turn_pinned, 1);

        assert!(s
            .remove_snap_holder(key, SnapHolder::Turn(3))
            .expect("移除 turn"));
        assert!(!s
            .remove_snap_holder(key, SnapHolder::Turn(3))
            .expect("重复移除幂等"));
        assert!(!s.snap_is_shared(key));
        assert_eq!(s.snap_holder_count(key), Some(1));

        let missing = SnapKey::at_boundary(ChainHash::new(0xA1));
        assert!(
            s.add_snap_holder(missing, SnapHolder::Session(7)).is_err(),
            "不在账必须响亮拒"
        );
        assert!(s.snap_holders(missing).is_none());
        assert_eq!(s.snap_holder_count(missing), None);
    }

    /// A1：同键重拍保留旧 holder，并登记新会话 holder；generation 递增。
    #[test]
    fn re_register_adds_holder_and_bumps_generation() {
        let mut s = StateStore::new(1, 1024);
        let key = SnapKey::at_boundary(ChainHash::new(0xA2));
        s.register_snap_owned(key, 1024, Tier::Gpu, SnapDurability::Durable, 7, 1);
        assert_eq!(
            s.snap_holders(key).expect("在账"),
            &BTreeSet::from([SnapHolder::Session(7)]),
            "owned 登记自动带 holder"
        );
        let g0 = s.snap_generation(key).expect("在账");
        s.register_snap_owned(key, 1024, Tier::Host, SnapDurability::Durable, 8, 2);
        assert_eq!(
            s.snap_holders(key).expect("在账"),
            &BTreeSet::from([SnapHolder::Session(7), SnapHolder::Session(8)]),
            "重拍不得清旧 holder，并登记新 holder"
        );
        assert_eq!(s.snap_generation(key), Some(g0 + 1), "generation 递增");
        assert_eq!(
            s.snap_session(key),
            Some((8, 2)),
            "旧 session 字段仍按最新登记走"
        );
    }

    /// A1：session 查询按 holders，不再只看主归属。
    #[test]
    fn session_snap_keys_follow_holders_not_primary_owner() {
        let mut s = StateStore::new(1, 1024);
        let key = SnapKey::at_boundary(ChainHash::new(0xA3));
        s.register_snap_owned(key, 1024, Tier::Gpu, SnapDurability::Durable, 7, 1);
        s.register_snap_owned(key, 1024, Tier::Gpu, SnapDurability::Durable, 8, 1);
        assert_eq!(s.session_snap_keys(7), vec![key], "A 仍持有");
        assert_eq!(s.session_snap_keys(8), vec![key], "B 也持有");
        assert_eq!(s.snap_session(key), Some((8, 1)), "主归属是最后写入者");
        assert!(s.snap_is_shared(key));

        assert_eq!(s.detach_session(7), 1, "只移除 A 的 holder");
        assert!(s.session_snap_keys(7).is_empty());
        assert_eq!(s.session_snap_keys(8), vec![key], "B 不受影响");
        assert_eq!(
            s.snap_role(key),
            Some(SnapRole::History),
            "仍有 B holder，角色不应被 A 的 detach 改写"
        );
    }

    /// A1：carry 走 `reclassify_snap_for_session` 时补登记 holder。
    #[test]
    fn reclassify_for_session_attaches_holder() {
        let mut s = StateStore::new(1, 1024);
        let key = SnapKey::at_boundary(ChainHash::new(0xA4));
        s.register_snap(key, 1024, Tier::Gpu, SnapDurability::Durable);
        assert!(s.session_snap_keys(9).is_empty());
        assert!(s.reclassify_snap_for_session(9, key, SnapRole::Tail));
        assert_eq!(s.session_snap_keys(9), vec![key]);
        assert_eq!(s.snap_role(key), Some(SnapRole::Tail));
        assert_eq!(s.detach_session(9), 1);
        assert!(s.session_snap_keys(9).is_empty());
    }

    /// A1：共享 key 禁止原地 rekey；最后一个 holder 释放后才可重挂。
    #[test]
    fn rekey_shared_key_is_rejected() {
        let mut s = StateStore::new(1, 1024);
        let old = SnapKey::at_boundary(ChainHash::new(0xA5));
        let new = SnapKey::at_boundary(ChainHash::new(0xA6));
        s.register_snap_owned(old, 1024, Tier::Gpu, SnapDurability::Durable, 7, 1);
        s.register_snap_owned(old, 1024, Tier::Gpu, SnapDurability::Durable, 8, 1);
        assert!(!s.rekey_snap(old, new), "共享 key 不得重挂");
        assert!(s.locate(old).is_some(), "旧键仍在账");
        assert!(s.locate(new).is_none(), "不得生成新键");

        assert_eq!(s.detach_session(8), 1);
        assert!(s.rekey_snap(old, new), "只剩一个 holder 时可重挂");
        assert!(s.locate(old).is_none());
        assert!(s.locate(new).is_some());
        assert_eq!(
            s.snap_holders(new).expect("新键在账"),
            &BTreeSet::from([SnapHolder::Session(7)]),
            "holder 随条目搬走"
        );
    }

    /// A1 安全门：共享/Turn pin 不进入全局淘汰候选；单 holder 仍可。
    #[test]
    fn shared_and_turn_pinned_keys_are_not_global_evict_candidates() {
        let mut s = StateStore::new(1, 1024);
        let kept = put(&mut s, 7, 100, SnapRole::History);
        s.register_snap_owned(kept, 1024, Tier::Gpu, SnapDurability::Durable, 8, 1);
        let turn = put(&mut s, 7, 101, SnapRole::History);
        s.add_snap_holder(turn, SnapHolder::Turn(3))
            .expect("turn pin");
        let single = put(&mut s, 7, 102, SnapRole::History);
        let keys: Vec<SnapKey> = s
            .evict_candidates(&[])
            .into_iter()
            .filter_map(|c| c.snap)
            .collect();
        assert!(!keys.contains(&kept), "共享 key 不进全局淘汰面");
        assert!(!keys.contains(&turn), "Turn pin 不进全局淘汰面");
        assert!(keys.contains(&single), "单 holder 仍可被选");
    }

    /// A1 安全门：会话配额替换不得选共享 victim。
    #[test]
    fn admission_replace_skips_shared_victim() {
        let mut s = StateStore::new(1, 1024);
        let shared = SnapKey::at_boundary(ChainHash::new(0xA7));
        s.register_snap_owned(shared, 1024, Tier::Gpu, SnapDurability::Durable, 7, 1);
        s.register_snap_owned(shared, 1024, Tier::Gpu, SnapDurability::Durable, 8, 1);
        let new = SnapKey::at_boundary(ChainHash::new(0xA8));
        assert_eq!(
            s.admit_snap(7, new, SnapDurability::Durable, policy(1), &[]),
            SnapAdmit::Skip(SnapSkip::SessionFull),
            "共享 victim 不得被 Replace"
        );
    }

    /// A2：drop 拒绝仍持有引用的 key；release 后才允许回收。
    #[test]
    fn drop_snap_refuses_holders_until_released() {
        let mut s = StateStore::new(1, 1024);
        let key = SnapKey::at_boundary(ChainHash::new(0xA9));
        s.register_snap_owned(key, 1024, Tier::Gpu, SnapDurability::Durable, 7, 1);
        assert!(matches!(s.drop_snap(key), Err(StoreError::Busy(_))));
        let (released, remaining) = s
            .release_snap_holder(key, SnapHolder::Session(7))
            .expect("释放 holder");
        assert!(released);
        assert_eq!(remaining, 0);
        assert_eq!(s.drop_snap(key).expect("无主后回收"), 1024);
        assert!(s.locate(key).is_none());
    }

    /// A3：Turn pin 阻止全局淘汰；释放 Turn 后 session holder 仍在。
    #[test]
    fn turn_pin_blocks_global_evict_and_keeps_session_after_release() {
        let mut s = StateStore::new(1, 1024);
        let key = SnapKey::at_boundary(ChainHash::new(0xAA));
        s.register_snap_owned(key, 1024, Tier::Gpu, SnapDurability::Durable, 7, 1);
        s.add_snap_holder(key, SnapHolder::Turn(3))
            .expect("turn pin");
        assert!(s.snap_has_any_turn_holder(key));
        assert!(
            s.evict_candidates(&[]).iter().all(|c| c.snap != Some(key)),
            "Turn pin 不进全局淘汰"
        );
        assert!(matches!(s.drop_snap(key), Err(StoreError::Busy(_))));

        let (released, remaining) = s
            .release_snap_holder(key, SnapHolder::Turn(3))
            .expect("释放 Turn");
        assert!(released);
        assert_eq!(remaining, 1, "Session holder 仍在");
        assert!(!s.snap_has_any_turn_holder(key));
        assert_eq!(s.session_snap_keys(7), vec![key]);

        let (released, remaining) = s
            .release_snap_holder(key, SnapHolder::Session(7))
            .expect("释放 Session");
        assert!(released);
        assert_eq!(remaining, 0);
        assert_eq!(s.drop_snap(key).expect("无主后回收"), 1024);
    }

    /// 重分类口：存在且持久 ⇒ 改角色；不存在/Transient = false。
    #[test]
    fn reclassify_snap_updates_role_only() {
        let mut s = StateStore::new(1, 1024);
        let k = put(&mut s, 21, 100, SnapRole::Tail);
        assert!(s.reclassify_snap(k, SnapRole::History), "存在 ⇒ 改角色");
        assert_eq!(s.snap_role(k), Some(SnapRole::History));
        assert_eq!(s.snap_durability(k), Some(SnapDurability::Durable));
        let t = put_transient(&mut s, 21, 101);
        assert!(!s.reclassify_snap(t, SnapRole::Tail), "Transient 不走本口");
        let missing = SnapKey::at_boundary(ChainHash::new(102));
        assert!(
            !s.reclassify_snap(missing, SnapRole::History),
            "不在账 ⇒ false"
        );
    }

    /// 会话关闭：内容保留，归属释放为无主 History；Transient 保持 Transient。
    #[test]
    fn detach_session_releases_assets_to_unowned_history() {
        let mut s = StateStore::new(1, 1024);
        let tail = put(&mut s, 7, 100, SnapRole::Tail);
        let hist = put(&mut s, 7, 101, SnapRole::History);
        let tr = put_transient(&mut s, 7, 102);
        let keep = put(&mut s, 8, 103, SnapRole::Tail);
        assert_eq!(s.detach_session(7), 3, "三条都改归属");
        assert_eq!(
            s.snap_session(tail),
            Some((crate::policy::NO_SESSION, 100)),
            "Tail → 无主"
        );
        assert_eq!(
            s.snap_role(tail),
            Some(SnapRole::History),
            "无主锚点降为 History"
        );
        assert_eq!(s.snap_role(hist), Some(SnapRole::History));
        assert_eq!(
            s.snap_durability(tr),
            Some(SnapDurability::Transient),
            "Transient 仍由 durability 表达"
        );
        assert_eq!(s.snap_session(keep), Some((8, 103)), "别的会话不动");
        assert_eq!(s.detach_session(7), 0, "幂等:已无归属");
    }

    /// 还有空位 ⇒ 直接新增，不为“腾一格”去驱逐。
    #[test]
    fn admit_adds_while_room() {
        let mut s = StateStore::new(1, 1024);
        for n in 0..3 {
            put(&mut s, 7, 100 + n, SnapRole::Tail);
        }
        for n in 0..6 {
            put(&mut s, 7, 200 + n, SnapRole::History);
        }
        let new = SnapKey::at_boundary(ChainHash::new(400));
        assert_eq!(
            s.admit_snap(7, new, SnapDurability::Durable, policy(20), &[],),
            SnapAdmit::Add,
            "9/20 ⇒ 直接新增"
        );
    }

    /// 满了：History 先走，History 空后才动 Tail；Tail 从最老 depth 开始。
    #[test]
    fn admit_replaces_history_before_tail() {
        let mut s = StateStore::new(1, 1024);
        for n in 0..2 {
            put(&mut s, 9, 100 + n, SnapRole::Tail);
        }
        let mut hist = Vec::new();
        for n in 0..3 {
            hist.push(put(&mut s, 9, 300 + n, SnapRole::History));
        }
        let p = policy(5);
        let new_tail = SnapKey::at_boundary(ChainHash::new(500));
        assert_eq!(
            s.admit_snap(9, new_tail, SnapDurability::Durable, p, &[]),
            SnapAdmit::Replace(hist[1]),
            "先替换局部最密的内部 History（300/301/302 的中间点），不碰 Tail"
        );
        let new_hist = SnapKey::at_boundary(ChainHash::new(501));
        assert_eq!(
            s.admit_snap(9, new_hist, SnapDurability::Durable, p, &[]),
            SnapAdmit::Replace(hist[1]),
            "新 History 也只替换内部 History（端点保留）"
        );

        // History 空后：Tail 从最老（depth 小）开始，最新尾最后。
        let mut t = StateStore::new(1, 1024);
        let a = put(&mut t, 11, 100, SnapRole::Tail);
        let _b = put(&mut t, 11, 101, SnapRole::Tail);
        let new = SnapKey::at_boundary(ChainHash::new(600));
        assert_eq!(
            t.admit_snap(11, new, SnapDurability::Durable, policy(2), &[]),
            SnapAdmit::Replace(a),
            "最老 Tail 先走"
        );
    }

    /// 同键 / Transient / 无会话归属：不参与会话上限（旧行为）。
    #[test]
    fn admit_touch_transient_and_unowned_bypass_cap() {
        let mut s = StateStore::new(1, 1024);
        let k = put(&mut s, 13, 100, SnapRole::Tail);
        assert_eq!(
            s.admit_snap(13, k, SnapDurability::Durable, policy(1), &[],),
            SnapAdmit::Touch
        );
        let t = SnapKey::at_boundary(ChainHash::new(101));
        assert_eq!(
            s.admit_snap(13, t, SnapDurability::Transient, policy(1), &[],),
            SnapAdmit::Add,
            "Transient 是 rollback 正确性路径，不因会话满而跳过"
        );
        let unowned = SnapKey::at_boundary(ChainHash::new(102));
        assert_eq!(
            s.admit_snap(
                crate::policy::NO_SESSION,
                unowned,
                SnapDurability::Durable,
                policy(1),
                &[],
            ),
            SnapAdmit::Add,
            "无会话归属 = 旧行为"
        );
        let legacy = SnapKey::at_boundary(ChainHash::new(103));
        assert_eq!(
            s.admit_snap(13, legacy, SnapDurability::Durable, policy(0), &[],),
            SnapAdmit::Add,
            "cap=0 = 不启用 per-session 上限"
        );
    }

    /// 保护面（active turn / capture 目标）不能被选成 admission victim。
    /// 单会话 GPU 上限：只在 GPU 内腾格，优先削 GPU History 的密集内部点；
    /// 不碰宿主副本；全部 GPU victim 被保护时响亮 Skip。
    #[test]
    fn admit_respects_session_device_cap() {
        let mut s = StateStore::new(1, 1024);
        let a = put(&mut s, 23, 100, SnapRole::History);
        let b = put(&mut s, 23, 200, SnapRole::History);
        let c = put(&mut s, 23, 300, SnapRole::History);
        // 宿主副本：GPU 上限满时绝不能被选为 victim。
        let host = SnapKey::at_boundary(ChainHash::new(50));
        s.register_snap_owned_role(
            host,
            1024,
            Tier::Host,
            SnapDurability::Durable,
            23,
            50,
            SnapRole::History,
        );
        let p = policy_device(10, 2);
        let new = SnapKey::at_boundary(ChainHash::new(400));
        assert_eq!(
            s.admit_snap(23, new, SnapDurability::Durable, p, &[]),
            SnapAdmit::Replace(b),
            "GPU 有 3 张、上限 2 ⇒ 削 GPU History 的密集内部点，不碰宿主"
        );
        assert_eq!(
            s.admit_snap(23, new, SnapDurability::Durable, p, &[a, b, c]),
            SnapAdmit::Skip(SnapSkip::SessionDeviceFull),
            "GPU victim 全被保护 ⇒ 响亮 Skip"
        );
    }

    #[test]
    fn admit_capture_durable_breaks_single_slot_cap_deadlock() {
        let mut s = StateStore::new(1, 1024);
        let old = put(&mut s, 23, 100, SnapRole::Tail);
        let p = policy_device(10, 1);
        let new = SnapKey::at_boundary(ChainHash::new(900));
        assert_eq!(
            admit_snap_for_capture(&s, 23, new, SnapDurability::Durable, p, &[old]),
            SnapAdmit::Replace(old),
            "cap=1 且旧尾受保护时 Durable 新边界必须让位推进（旧实现永久 Skip）"
        );
        // Transient 走旧语义（Add；engine 侧 Replace 分支仍拒绝顶掉 Durable）
        let tr = SnapKey::at_boundary(ChainHash::new(901));
        assert_eq!(
            admit_snap_for_capture(&s, 23, tr, SnapDurability::Transient, p, &[old]),
            SnapAdmit::Add
        );
    }

    #[test]
    fn admit_never_picks_protected_victim() {
        let mut s = StateStore::new(1, 1024);
        let a = put(&mut s, 17, 100, SnapRole::History);
        let b = put(&mut s, 17, 101, SnapRole::History);
        let p = policy(2);
        let new = SnapKey::at_boundary(ChainHash::new(700));
        assert_eq!(
            s.admit_snap(17, new, SnapDurability::Durable, p, &[a],),
            SnapAdmit::Replace(b),
            "保护 a ⇒ 只能换 b"
        );
        assert_eq!(
            s.admit_snap(17, new, SnapDurability::Durable, p, &[a, b],),
            SnapAdmit::Skip(SnapSkip::SessionFull),
            "全被保护 ⇒ 不替换"
        );
    }
}


/// **状态快照域淘汰序的一条**(诊断;会话感知淘汰的可观测面)。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SnapEvictPreview {
    /// 快照键。
    pub key: SnapKey,
    /// 会话归属(0 = 无)。
    pub session: u64,
    /// 边界块号(同会话内深者先走)。
    pub depth: usize,
    /// 是否为生成段(逐出即丢)。
    pub transient: bool,
    /// 持久角色（Tail / History；Transient 看 `transient`）。
    pub role: crate::gdn::SnapRole,
}

/// store 组合核心:两个独立管理器 + 一层关联。
///
/// **收编后**(§23.1):KV 块账房的全部状态(槽池/内容身份树/宿主物理)只住 [`KvBlockStore`];
/// 本层不另记一份 —— `ledger` 只记 store 自管面(状态快照域/保留面/弹性面),
/// KV 块面的真源 = 账域的报告(`KvBlockStats`)。
/// **快照与其 KV 边界块的配对视图**（`StoreCore::snap_kv_pair`）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(dead_code)] // low-level test/internal API
pub struct SnapKvPair {
    /// 快照所在层。
    pub snap_tier: crate::Tier,
    /// 对应 KV 边界块的载体（设备槽/宿主/盘）。
    pub kv: crate::Carrier,

}
