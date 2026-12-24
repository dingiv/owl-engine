//! 卡级预算分解 + 准入判据(设计卷 §2.2/§2.3/§2.4 的式子,唯一落点)。
//!
//! ```text
//! V_avail(卡)   = V_card − 权重 − 运行底价 − Σ_active GDN 行 − 草稿池
//! N*(dense 上限) = V_avail / k                      ← 容量线①
//! 准入面(face)  = kv_face_bytes > 0 ? 池 : V_avail  ← 固定池档 / 动态池档(§23.2)
//! 准入(turn_i) ⇔ Σ_active floor_j + floor_i + 缓存驻留 + 弹性余量 ≤ face
//!                ∧ #active_turn + 1 ≤ gdn_slots
//! ```
//!
//! **A5.1 律**:整卡预算入参的每一项都必须来自实测;缺项(0)在 engine `VramBudget::decompose` 里
//! 只允许"确实为 0 的项"(草稿池关/host 关),权重与运行底价为 0 = 分解失败。
//! **例外 = 固定池档**(`kv_face_bytes > 0`):准入判据走池墙,卡级三项可以不实测
//! (记 0,报告面由 engine 的 `VramBudget::card_measured` 标出"未实测";绝不静默)。

use crate::utils::error::{StoreError, StoreResult};

/// **Store 存储容量入参**（存储层几何/配额事实；整卡预算归 engine）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StorageCapacity {
    /// 页宽（token/页）。
    pub page_tokens: usize,
    /// 每 token KV 字节。
    pub kv_bytes_per_token: usize,
    /// host 层上限（0 = 关层）。
    pub host_bytes: usize,
    /// 磁盘层上限（0 = 关层）。
    pub disk_bytes: usize,
    /// 每活跃 turn 的 GDN 行字节。
    pub gdn_row_bytes: usize,
}

/// per-turn 预算诉求 = **KVMem 式损失的耐受度**(设计卷 §2.4)。
///
/// **单位 = 页**(页宽由 `StorageCapacity::page_tokens` 定义) —— A7 收口
/// (2026-10-19):旧版是 `Bytes`,与块表/池容量的页口径各算一套;现在地板
/// 与池下限/(链增长)共用同一把尺。字节只在**报告面**由 `floor_bytes` 派生。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TurnFloor {
    /// 零耐受:`dense_floor = ceil(N/page)` 页 ⇒ **禁用选择层**,不足即响亮拒/排队。
    Strict,
    /// 直接显存地板(**页数**);越小 = 越耐受近似。`0` = 允许全量下沉
    /// (仅受窗口墙约束)。高于本 turn 的 `ctx` 页数时按 `ctx` 页数封顶。
    Pages(usize),
}

impl TurnFloor {
    /// 本 turn 的**页数地板**(未封顶的入参 → 实际生效页数)。
    pub fn floor_pages(self, ctx_tokens: usize, page_tokens: usize) -> usize {
        let page = page_tokens.max(1);
        let ctx_pages = ctx_tokens.div_ceil(page);
        match self {
            TurnFloor::Strict => ctx_pages,
            TurnFloor::Pages(n) => n.min(ctx_pages),
        }
    }

    /// 本 turn 的直接显存地板字节数。
    ///
    /// **页粒度**:`floor_pages × page_tokens × kv_bytes_per_token` —— 与
    /// 链增长(`div_ceil`)同源;`ctx` 非页对齐时地板**向上取整到页数**
    /// (与设备上的整页分配一致)。
    pub fn floor_bytes(
        self,
        ctx_tokens: usize,
        page_tokens: usize,
        kv_bytes_per_token: usize,
    ) -> usize {
        let page = page_tokens.max(1);
        self.floor_pages(ctx_tokens, page)
            .saturating_mul(page)
            .saturating_mul(kv_bytes_per_token)
    }

    /// 是否零耐受(禁选择层)。
    pub fn is_strict(self) -> bool {
        matches!(self, TurnFloor::Strict)
    }
}

/// 活跃 turn 的在飞占用(准入面的状态;方法自肃,只改自身)。
///
/// 四个面(§23.2 拆分规则):
/// ```text
/// reserved     = Σ_active turn 的实占地板(不可动;G2b 保留额)
/// session_held = idle 会话还持着的 KV 历史(不可动;目标模型 §2.3 里它应可动)
/// cache        = 纯缓存面(可动/可驱逐/可下沉)
/// elastic      = 地板之上的灵活面(可动;B 轴预留)
/// ⇒ committed = reserved + session_held + cache
/// ⇒ evictable = cache + elastic
/// ```
/// 固定池档下引擎同步后 `committed = 池实占`(**精确**,不双算)。
#[derive(Debug, Default)]
pub struct Admission {
    active: std::collections::BTreeMap<u64, ActiveTurn>,
    /// 缓存面驻留(可驱逐)。
    cache_bytes: usize,
    /// 非 turn 归属的**不可动面**(idle 会话持着的历史;引擎段边界同步)。
    session_held_bytes: usize,
    /// 活跃块槽宽(字节;`0` = 未接块身份,退回按 turn floor 求和)。
    slot_bytes: usize,
}

#[derive(Clone, Debug, Default)]
struct ActiveTurn {
    floor_bytes: usize,
    elastic_bytes: usize,
    /// 本 turn 持有的设备块槽(共享前缀会出现在多个 turn 的集合里,
    /// `Admission::reserved_bytes` 取并集,不按会话表长度重复计数)。
    slots: std::collections::BTreeSet<u32>,
}

impl Admission {
    /// 空账。
    pub fn new() -> Self {
        Self::default()
    }

    /// 登记一个活跃 turn(准入前置:engine 已用整卡预算判过)。
    pub fn admit(
        &mut self,
        turn: u64,
        floor_bytes: usize,
        elastic_bytes: usize,
    ) -> StoreResult<()> {
        if self.active.contains_key(&turn) {
            return Err(StoreError::Invariant(format!("turn {turn} 已在活跃集")));
        }
        self.active.insert(
            turn,
            ActiveTurn {
                floor_bytes,
                elastic_bytes,
                ..ActiveTurn::default()
            },
        );
        Ok(())
    }

    /// 释放(终结)一个 turn。
    pub fn release(&mut self, turn: u64) -> StoreResult<(usize, usize)> {
        let t = self
            .active
            .remove(&turn)
            .ok_or_else(|| StoreError::Unknown(format!("turn {turn}")))?;
        Ok((t.floor_bytes, t.elastic_bytes))
    }

    /// **在册活跃 turn 的 id**（孤儿对账用；顺序 = turn id）。
    pub fn active_ids(&self) -> impl Iterator<Item = u64> + '_ {
        self.active.keys().copied()
    }

    /// 弹性余量增删(池压力下回收/恢复;地板不动 —— 保留额不变量)。
    #[cfg(test)]
    pub fn set_elastic(&mut self, turn: u64, bytes: usize) -> StoreResult<()> {
        let t = self
            .active
            .get_mut(&turn)
            .ok_or_else(|| StoreError::Unknown(format!("turn {turn}")))?;
        t.elastic_bytes = bytes;
        Ok(())
    }

    /// **保留额更新**(活跃 turn 的设备实占;设计卷 §23.2):turn 增长过程中
    /// 由引擎在段边界同步(与 `set_elastic` 同形 —— 登记一次、更新多次)。
    ///
    /// 为什么不用 `admit` 重登记:重登记会丢掉 `elastic`(两个字段各有语义,
    /// 更新旧一个不许顺手清另一个)。
    #[cfg(test)]
    pub fn set_floor(&mut self, turn: u64, bytes: usize) -> StoreResult<()> {
        let t = self
            .active
            .get_mut(&turn)
            .ok_or_else(|| StoreError::Unknown(format!("turn {turn}")))?;
        t.floor_bytes = bytes;
        Ok(())
    }

    /// **活跃块集合更新**(段边界;P0-3)。
    ///
    /// `slots` = 本 turn 当前持有的设备块槽号;多 turn 共享前缀时同一槽号
    /// 出现在多个集合里,保留面按**并集**计,不再把共享块算两次。
    /// `slot_bytes` 在首次调用时定档;后续不一致 = 装配错(响亮拒)。
    pub fn set_active_slots(
        &mut self,
        turn: u64,
        slots: impl IntoIterator<Item = u32>,
        slot_bytes: usize,
    ) -> StoreResult<()> {
        if slot_bytes == 0 {
            return Err(StoreError::Invariant(
                "set_active_slots: slot_bytes = 0".into(),
            ));
        }
        // **先校验 turn 再定档**：旧顺序会先把 `slot_bytes` 写死，
        // 再因 turn 缺失返回错误，留下“宽度已变、活跃集未变”的半态。
        if !self.active.contains_key(&turn) {
            return Err(StoreError::Unknown(format!("turn {turn}")));
        }
        if self.slot_bytes == 0 {
            self.slot_bytes = slot_bytes;
        } else if self.slot_bytes != slot_bytes {
            return Err(StoreError::Invariant(format!(
                "set_active_slots: 槽宽漂移 {} ≠ {slot_bytes}",
                self.slot_bytes
            )));
        }
        let blocks: std::collections::BTreeSet<u32> = slots.into_iter().collect();
        let t = self
            .active
            .get_mut(&turn)
            .ok_or_else(|| StoreError::Unknown(format!("turn {turn}")))?;
        t.floor_bytes = blocks.len().saturating_mul(slot_bytes);
        t.slots = blocks;
        Ok(())
    }

    /// 活跃 turn 是否在册（段边界同步的预检口）。
    pub fn has_active(&self, turn: u64) -> bool {
        self.active.contains_key(&turn)
    }

    /// 已定档的活跃槽宽（0 = 尚未接过块身份）。
    pub fn slot_bytes(&self) -> usize {
        self.slot_bytes
    }

    /// 缓存面驻留登记(入账/出账由调用方配对)。
    pub fn set_cache_bytes(&mut self, bytes: usize) {
        self.cache_bytes = bytes;
    }

    /// **非 turn 归属的不可动面**(例:idle 会话还持着的 KV 历史)。
    ///
    /// 它必须单独占一格:算进 `cache` ⇒ 准入会先把话说满(`EvictThen`)
    /// 而搬家时 `Busy`;算进 `reserved` ⇒ 保留额报告失真(G2b)。
    pub fn set_session_held(&mut self, bytes: usize) {
        self.session_held_bytes = bytes;
    }

    /// 活跃 turn 数。
    pub fn active_turns(&self) -> usize {
        self.active.len()
    }

    /// 保留面合计(**唯一**活跃块字节 —— 共享前缀只计一次)。
    ///
    /// - 未接块身份(`slot_bytes = 0`,旧测试/非块资产)= 各 turn floor 之和；
    /// - 已接块身份 = 槽号并集；**尚未分配块表**的 turn（刚 `commit_admission`、
    ///   第一次段边界 sync 之前）用 `floor_bytes` 计入，不能按空槽集算 0。
    pub fn reserved_bytes(&self) -> usize {
        if self.slot_bytes == 0 {
            return self.active.values().map(|t| t.floor_bytes).sum();
        }
        let union: std::collections::BTreeSet<u32> = self
            .active
            .values()
            .flat_map(|t| t.slots.iter().copied())
            .collect();
        let unassigned: usize = self
            .active
            .values()
            .filter(|t| t.slots.is_empty())
            .map(|t| t.floor_bytes)
            .sum();
        union
            .len()
            .saturating_mul(self.slot_bytes)
            .saturating_add(unassigned)
    }

    /// 弹性面合计(可驱逐)。
    pub fn elastic_bytes(&self) -> usize {
        self.active.values().map(|t| t.elastic_bytes).sum()
    }

    /// 缓存面(可驱逐)。
    pub fn cache_bytes(&self) -> usize {
        self.cache_bytes
    }

    /// 非 turn 归属的不可动面(idle 会话持着的历史)。
    pub fn session_held_bytes(&self) -> usize {
        self.session_held_bytes
    }
}

/// 准入判决(结构化:调用方据此决策,不解析字符串)。
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AdmissionVerdict {
    /// 直接准入(余量够)。
    Admit {
        /// 授予的直接显存地板(字节)。
        floor_bytes: usize,
    },
    /// 先驱逐再准入(差额 = `need_bytes`,可动面 = 缓存 + 弹性余量)。
    EvictThen {
        /// 授予的地板。
        floor_bytes: usize,
        /// 需腾出的字节。
        need_bytes: usize,
    },
    /// 排队(策略允许等待;资源可能稍后释放)。
    Queue {
        /// 原因(给人看)。
        reason: String,
    },
    /// **响亮拒**(`Strict` 且装不下 —— 绝不降级成近似)。
    Reject {
        /// 原因(含具体数字)。
        reason: String,
    },
}

// ───────────────────────── 池容量纯算式 ─────────────────────────

/// 主池 / 草稿池 / MTP 链的**逐 token 线性项**。
///
/// engine 只负责把模型几何映射成这三个字节数;求和与解释归本模块,
/// 避免 `pool_cap`、`[ctx-max]` 与测试各算一遍。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PoolTokenTerms {
    /// 主池 KV:全注意力层 × (K+V) × hkv × hd × elem。
    pub main_kv: usize,
    /// 草稿池按 token 线性的部分(DFlash2 ring 档为 0)。
    pub draft_pool: usize,
    /// MTP 草稿链按 token 线性的部分(ring 档为 0)。
    pub mtp_chain: usize,
}

impl PoolTokenTerms {
    /// 显式构造(三个字节数都由调用方给出)。
    pub fn new(main_kv: usize, draft_pool: usize, mtp_chain: usize) -> Self {
        Self {
            main_kv,
            draft_pool,
            mtp_chain,
        }
    }

    /// 每 token 合计字节。
    pub fn total(self) -> usize {
        self.main_kv + self.draft_pool + self.mtp_chain
    }

    /// 一行可读分解(给 `[ctx-max]` / `[vram-gov]` 用)。
    pub fn explain(self) -> String {
        format!(
            "主池 {}B + 草稿池 {}B + MTP 链 {}B",
            self.main_kv, self.draft_pool, self.mtp_chain
        )
    }
}

/// 治理器之后的固定分配项输入。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PoolFixedInputs {
    /// GDN 层数。
    pub gdn_layers: usize,
    /// 活跃 turn 格数。
    pub gdn_slots: usize,
    /// 单层单格元素数(四件套之和)。
    pub gdn_slot_elems: usize,
    /// GDN 状态元素字节(f32 = 4)。
    pub gdn_elem_bytes: usize,
    /// 前缀快照槽数。
    pub snap_device_slots: usize,
    /// 草稿 ring 字节(DFlash2 / MTP ring)。
    pub draft_ring_bytes: usize,
    /// 是否分配 spec 回滚快照。
    pub spec_snapshot: bool,
    /// 是否分配 query replay 回滚快照。
    pub replay_snapshot: bool,
}

/// 治理器之后的固定分配项(全部是真实分配,不含图 slab / warmup)。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PoolFixedTerms {
    /// GDN 状态格(`gdn_slots × 每行字节`)。
    pub gdn_grid: usize,
    /// GDN 前缀快照池。
    pub gdn_snap: usize,
    /// spec 回滚专用快照。
    pub spec_snap: usize,
    /// query replay 回滚缓冲。
    pub replay_snap: usize,
    /// 草稿池 ring(固定项)。
    pub draft_ring: usize,
}

impl PoolFixedTerms {
    /// 从几何事实编译固定项(唯一公式)。
    pub(crate) fn from_inputs(i: PoolFixedInputs) -> Self {
        let grid = i
            .gdn_layers
            .saturating_mul(i.gdn_slots)
            .saturating_mul(i.gdn_slot_elems)
            .saturating_mul(i.gdn_elem_bytes);
        let row = i
            .gdn_layers
            .saturating_mul(i.gdn_slot_elems)
            .saturating_mul(i.gdn_elem_bytes);
        Self {
            gdn_grid: grid,
            gdn_snap: i.snap_device_slots.saturating_mul(row),
            // spec 状态缓冲是**一整套 [gdn_slots, row]**（2026-11-27 verify-split；
            // 旧形态按 max_batch 开 N 份单行，实际字节相同）。
            spec_snap: if i.spec_snapshot {
                row.saturating_mul(i.gdn_slots)
            } else {
                0
            },
            replay_snap: if i.replay_snapshot { row } else { 0 },
            draft_ring: i.draft_ring_bytes,
        }
    }

    /// 固定项合计。
    pub fn total(self) -> usize {
        self.gdn_grid + self.gdn_snap + self.spec_snap + self.replay_snap + self.draft_ring
    }

    /// 一行可读分解(给 `[vram-gov]` 用)。
    pub fn explain(self) -> String {
        let mib = |v: usize| v as f64 / 1048576.0;
        format!(
            "gdn格 {:.0}MiB + gdn快照 {:.0}MiB + spec快照 {:.0}MiB + replay快照 {:.0}MiB + 草稿ring {:.0}MiB",
            mib(self.gdn_grid),
            mib(self.gdn_snap),
            mib(self.spec_snap),
            mib(self.replay_snap),
            mib(self.draft_ring)
        )
    }
}

/// 池容量算式的输入(全部为显式事实)。
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct PoolCapInputs {
    /// 卡标称总字节(驱动 `total`)。
    pub card_total_bytes: u64,
    /// 池前驱动 `free`(字节;0 = 无设备读数,走旧口径)。
    pub card_free_bytes: u64,
    /// 池前引擎 live 基线(仅在 `card_free_bytes == 0` 的旧口径里使用)。
    pub live_baseline_bytes: u64,
    /// 显存治理占比(`0` = 禁用;`1.0` 合法 = 吃满 total,reserve 仍生效)。
    pub vram_budget: f64,
    /// 显式预留(驱动/allocator/瞬态安全垫)。
    pub reserve_bytes: u64,
    /// 治理器之后的固定分配(GDN 格/快照/草稿 ring 等;不含主 KV 池)。
    pub fixed_after_bytes: usize,
    /// 主池每 token 字节(必须 > 0)。
    pub per_token_bytes: usize,
}

/// 池容量结果(保留中间量供 `[vram-gov]` 取证)。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PoolCap {
    /// 预算允许的池 token 上限。
    pub cap_tokens: usize,
    /// `base − reserve − fixed_after`(可为负;负值按 0 计容量)。
    pub budget_bytes: i64,
    /// `free` 与 target 上限取小后的预算基。
    pub base_bytes: i64,
    /// `free − total×(1−target)`(target 上限,可为负)。
    pub target_cap_bytes: i64,
    /// 实际使用的 live 基线(仅旧口径参考)。
    pub live_baseline_bytes: u64,
}

/// 计算池 token 上限;返回 `None` = 治理禁用。
///
/// 这是 `StatePool::alloc` 与报告面共用的**唯一**容量公式。调用方只负责
/// 收集 `PoolCapInputs` 并打印结果,不再在 engine 里复制算式。
pub(crate) fn pool_cap_tokens(inputs: PoolCapInputs) -> StoreResult<Option<PoolCap>> {
    if inputs.per_token_bytes == 0 {
        return Err(StoreError::Budget(
            "pool_cap: per_token_bytes = 0(池容量算式无分母)".into(),
        ));
    }
    // `vram_budget = 0` = 治理禁用;`1.0` 是合法档(吃满总显存,reserve 仍是
    // 唯一缓冲)。旧条件写 `target < 1.0` 会把 1.0 当禁用 ⇒ 硬预算静默失效。
    if !inputs.vram_budget.is_finite() || inputs.vram_budget <= 0.0 || inputs.card_total_bytes == 0
    {
        return Ok(None);
    }

    let free = inputs.card_free_bytes;
    let total = inputs.card_total_bytes;
    let target_cap = free as i64 - ((total as f64 * (1.0 - inputs.vram_budget)) as i64);
    let live = inputs.live_baseline_bytes;
    // 无 free 落账(测试/旧路)⇒ 回退旧口径。
    let base = if free > 0 {
        (free as i64).min(target_cap.max(0))
    } else {
        (total as f64 * inputs.vram_budget) as i64 - live as i64
    };
    let budget = base - inputs.reserve_bytes as i64 - inputs.fixed_after_bytes as i64;
    let cap_tokens = (budget.max(0) as u64 / inputs.per_token_bytes as u64) as usize;
    Ok(Some(PoolCap {
        cap_tokens,
        budget_bytes: budget,
        base_bytes: base,
        target_cap_bytes: target_cap,
        live_baseline_bytes: live,
    }))
}

#[cfg(test)]
mod pool_tests {
    use super::*;

    const GIB: u64 = 1 << 30;
    const MIB: u64 = 1 << 20;

    fn inputs() -> PoolCapInputs {
        PoolCapInputs {
            card_total_bytes: 24 * GIB,
            card_free_bytes: 20 * GIB,
            live_baseline_bytes: 0,
            vram_budget: 0.5,
            reserve_bytes: GIB,
            fixed_after_bytes: MIB as usize,
            per_token_bytes: MIB as usize,
        }
    }

    #[test]
    fn target_cap_clamps_free() {
        // target = 0.5 ⇒ target_cap = 20G − 24G×0.5 = 8G;
        // budget = 8G − 1G − 1M ⇒ cap = 7167 tok。
        let cap = pool_cap_tokens(inputs())
            .expect("formula")
            .expect("enabled");
        assert_eq!(cap.target_cap_bytes, (8 * GIB) as i64);
        assert_eq!(cap.base_bytes, (8 * GIB) as i64);
        assert_eq!(cap.budget_bytes, (7 * GIB - MIB) as i64);
        assert_eq!(cap.cap_tokens, 7167);
    }

    #[test]
    fn free_zero_falls_back_to_live_baseline() {
        let mut i = inputs();
        i.card_free_bytes = 0;
        i.live_baseline_bytes = GIB;
        // 旧口径:24G×0.5 − 1G = 11G;再减 reserve/fixed ⇒ 10G−1M。
        let cap = pool_cap_tokens(i).expect("formula").expect("enabled");
        assert_eq!(cap.base_bytes, (11 * GIB) as i64);
        assert_eq!(cap.budget_bytes, (10 * GIB - MIB) as i64);
        assert_eq!(cap.cap_tokens, 10239);
    }

    #[test]
    fn negative_budget_has_zero_capacity() {
        let mut i = inputs();
        i.card_free_bytes = GIB;
        i.reserve_bytes = 4 * GIB;
        let cap = pool_cap_tokens(i).expect("formula").expect("enabled");
        assert!(cap.budget_bytes < 0);
        assert_eq!(cap.cap_tokens, 0);
    }

    #[test]
    fn disabled_when_budget_or_total_is_zero() {
        let mut i = inputs();
        i.vram_budget = 0.0;
        assert!(pool_cap_tokens(i).expect("formula").is_none());

        let mut i = inputs();
        i.card_total_bytes = 0;
        assert!(pool_cap_tokens(i).expect("formula").is_none());
    }

    #[test]
    fn full_budget_is_legal_and_uses_free() {
        let mut i = inputs();
        i.vram_budget = 1.0;
        let cap = pool_cap_tokens(i).expect("formula").expect("enabled");
        assert_eq!(cap.target_cap_bytes, (20 * GIB) as i64);
        assert_eq!(cap.base_bytes, (20 * GIB) as i64);
        assert_eq!(cap.cap_tokens, 19455);
    }

    #[test]
    fn token_terms_sum_and_explain() {
        let t = PoolTokenTerms::new(10, 20, 30);
        assert_eq!(t.total(), 60);
        assert_eq!(t.explain(), "主池 10B + 草稿池 20B + MTP 链 30B");
    }

    #[test]
    fn fixed_terms_sum_only_real_allocations() {
        let t = PoolFixedTerms::from_inputs(PoolFixedInputs {
            gdn_layers: 2,
            gdn_slots: 3,
            gdn_slot_elems: 5,
            gdn_elem_bytes: 4,
            snap_device_slots: 2,
            draft_ring_bytes: 100,
            spec_snapshot: true,
            replay_snapshot: true,
        });
        assert_eq!(t.gdn_grid, 120);
        assert_eq!(t.gdn_snap, 80);
        // spec 状态缓冲 = gdn_slots 行（每行 gdn_layers × gdn_slot_elems × 4B）
        assert_eq!(t.spec_snap, 120);
        assert_eq!(t.replay_snap, 40);
        assert_eq!(t.draft_ring, 100);
        assert_eq!(t.total(), 460);
        assert!(t.explain().contains("草稿ring"));
    }

    #[test]
    fn zero_per_token_is_rejected() {
        let mut i = inputs();
        i.per_token_bytes = 0;
        let err = pool_cap_tokens(i).expect_err("must reject");
        assert!(matches!(err, StoreError::Budget(_)));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unassigned_turn_floor_counts_before_slots() {
        let mut a = Admission::new();
        a.admit(1, 0, 0).expect("t1");
        a.set_active_slots(1, [1u32], 1 << 20).expect("t1 slots");
        a.admit(2, 2 << 20, 0).expect("t2 floor");
        assert_eq!(a.reserved_bytes(), 3 << 20, "1MiB 并集 + 2MiB 未分配 floor");
    }

    #[test]
    fn active_slots_missing_turn_does_not_set_width() {
        let mut a = Admission::new();
        assert!(a.set_active_slots(1, [1u32], 1 << 20).is_err());
        assert_eq!(a.slot_bytes(), 0, "失败不得把槽宽定死");
    }

    #[test]
    fn floor_is_page_granular_and_capped() {
        assert_eq!(TurnFloor::Strict.floor_pages(100, 32), 4);
        assert_eq!(
            TurnFloor::Strict.floor_bytes(100, 32, 32 * 1024),
            4 << 20
        );
        assert_eq!(TurnFloor::Strict.floor_pages(96, 32), 3);
        assert_eq!(TurnFloor::Pages(2).floor_pages(100, 32), 2);
        assert_eq!(TurnFloor::Pages(9).floor_pages(100, 32), 4);
        assert_eq!(TurnFloor::Pages(0).floor_bytes(100, 32, 32 * 1024), 0);
        assert_eq!(TurnFloor::Pages(1).floor_bytes(0, 32, 32 * 1024), 0);
    }

    #[test]
    fn shared_prefix_is_counted_once() {
        let mut a = Admission::new();
        a.admit(1, 0, 0).expect("t1");
        a.admit(2, 0, 0).expect("t2");
        a.set_active_slots(1, [1u32, 2], 1 << 20).expect("t1 slots");
        a.set_active_slots(2, [1u32, 2, 3], 1 << 20)
            .expect("t2 slots");
        assert_eq!(a.reserved_bytes(), 3 << 20, "共享块只计一次");
        a.release(1).expect("release");
        assert_eq!(a.reserved_bytes(), 3 << 20);
    }
}
