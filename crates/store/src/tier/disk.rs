//! 磁盘层(S6;设计卷 §3.5「磁盘 D = 缓存目录配额」/ §15.4 磁盘 connector)。
//!
//! # 位置:三层的最后一层(**store 零 I/O**)
//!
//! 层级次序(GPU → 宿主 → 磁盘)里,磁盘是**内容不丢的最后一站**:
//! 只有磁盘也放不下时才真丢(§12.3)。本文件**只做账与计划**:
//!
//! ```text
//! plan_spill(key)  -> SpillPlan { tmp, path, bytes }   调用方写 tmp + rename(原子)
//! commit_spill(&p)                                      落账(内容已写定)
//! plan_fill(key)   -> FillPlan  { path, bytes }         调用方读盘
//! touch(key)                                            命中/回填 = 触达
//! plan_evict(need, protect) -> Vec<(K, PathBuf)>        只出计划(最老先)
//! commit_evict(keys)                                    出账(文件删除由调用方)
//! adopt(entries)                                        启动扫描后**回填账**(不搬内容)
//! ```
//!
//! **为什么 I/O 不在 store**(§21 裁决):文件读写会阻塞命令线程(§15.4 实测警告),
//! 必须由 engine 在 `spawn_blocking`(或专用 I/O 线程)里做 ⇒ store 出计划、
//! engine 执行、回来 `commit_*`。这与 engine `io::moves` 的 dtoh/upload 同一条律：
//! store 只描述，engine 执行。
//!
//! # 磁盘 = **权威副本**,宿主 = 缓存
//!
//! `commit_fill` **不删磁盘条目**(只触达):回灌是"读回宿主",磁盘副本继续留着 ——
//! 于是宿主再次满时还能逐回磁盘(零丢内容),而不是"读一次就没了"。
//! 磁盘条目的消失只有两条路:`commit_evict`(真删)与 `adopt` 时的大小不符隔离。
//!
//! # 启动回加载(用户 2026-10-19 裁决)
//!
//! 进程重启后磁盘上的内容仍在 ⇒ 启动时**扫目录回填账**(`adopt`),
//! 内容**惰性**读回(命中时才 `plan_fill`)—— 27B 一条快照 159 MiB,
//! 全量预读会把启动拖垮;账先回来,内容按需。

pub(crate) mod index;
mod ops;
mod store;
pub(crate) mod trim;
pub use index::{ChainIndex, decode_chain_index, encode_chain_index};
pub use store::DiskStore;
pub use trim::{DiskResident, disk_resident};
pub(crate) use trim::BootDiskTrimPlan;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use crate::utils::error::{StoreError, StoreResult};
use crate::utils::id::{ChainHash, SnapKey};
use crate::tier::shared_budget::SharedTierBudgetRef;

/// 磁盘层的键:内容身份 → **文件名**(可逆)。
///
/// 名字里带账域前缀(`kv-` / `snap-`)⇒ 同一目录可混放两个账域,重启扫描不会串账域。
pub trait DiskKey: Ord + Copy + std::fmt::Debug {
    /// 文件名主干(不含 `.bin`)。
    fn stem(self) -> String;
    /// 反解析(启动扫描用);不认识的形状 = `None`(**不猜**)。
    fn parse_stem(s: &str) -> Option<Self>;
}

impl DiskKey for ChainHash {
    fn stem(self) -> String {
        format!("kv-{:016x}", self.raw())
    }
    fn parse_stem(s: &str) -> Option<Self> {
        s.strip_prefix("kv-")
            .and_then(|h| u64::from_str_radix(h, 16).ok())
            .map(ChainHash::new)
    }
}

impl DiskKey for SnapKey {
    fn stem(self) -> String {
        format!("snap-{:016x}", self.boundary().raw())
    }
    fn parse_stem(s: &str) -> Option<Self> {
        s.strip_prefix("snap-")
            .and_then(|h| u64::from_str_radix(h, 16).ok())
            .map(|v| SnapKey::at_boundary(ChainHash::new(v)))
    }
}

/// KV 内容文件名主干（不含扩展名）。
pub fn kv_index_stem(tail: ChainHash) -> String {
    <ChainHash as DiskKey>::stem(tail)
}

/// `.bin` 文件名 → KV 内容键（不认识 = `None`）。
pub fn kv_disk_key_of_file(name: &str) -> Option<ChainHash> {
    name.strip_suffix(".bin")
        .and_then(<ChainHash as DiskKey>::parse_stem)
}

/// `.bin` 文件名 → 快照内容键（不认识 = `None`）。
pub fn snap_disk_key_of_file(name: &str) -> Option<SnapKey> {
    name.strip_suffix(".bin")
        .and_then(<SnapKey as DiskKey>::parse_stem)
}

/// 磁盘驻留的一条(账)。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DiskEntry {
    /// 内容文件路径(最终名,非 `.tmp`)。
    pub path: PathBuf,
    /// 字节数(= 逻辑块字节)。
    pub bytes: usize,
    last_use: u64,
}

/// **溢写计划**(调用方执行:写 `tmp` → `rename` 到 `path`;
/// 先写中间文件再原子改名 ⇒ 崩溃不留半块)。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpillPlanOf<K> {
    /// 逻辑块身份。
    pub key: K,
    /// 中间文件(**先写它再 rename** ⇒ 崩溃不留半块)。
    pub tmp: PathBuf,
    /// 最终路径。
    pub path: PathBuf,
    /// 字节数。
    pub bytes: usize,
}

/// **回填计划**(调用方执行:读 `path`)。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FillPlanOf<K> {
    /// 逻辑块身份。
    pub key: K,
    /// 内容路径。
    pub path: PathBuf,
    /// 字节数。
    pub bytes: usize,
}

/// 驱动计划(engine 调用):**要腾磁盘**时按序删这些文件。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DiskEvictPlanOf<K> {
    /// 待删条目(最老在前)。
    pub victims: Vec<(K, PathBuf)>,
    /// 合计字节(按账算)。
    pub freed_bytes: usize,
}

impl<K> Default for DiskEvictPlanOf<K> {
    fn default() -> Self {
        Self {
            victims: Vec::new(),
            freed_bytes: 0,
        }
    }
}

/// 启动扫描的**回填报告**(响亮:不认识的/装不下的逐条列出)。
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AdoptReport {
    /// 成功入账条数。
    pub adopted: usize,
    /// 成功入账字节。
    pub bytes: usize,
    /// 被隔离的条目(路径 + 原因)—— **不静默**。
    pub skipped: Vec<(PathBuf, String)>,
}

impl AdoptReport {
    /// 是否完全干净(无隔离)。
    pub fn is_clean(&self) -> bool {
        self.skipped.is_empty()
    }
}

/// 磁盘层(有界 + 可驱逐 + 启动可恢复)。
///
/// 形态律:
/// 1. **有界**:`budget_bytes = 0` = 关层(任何溢写都**响亮拒**);越界同样拒,
///    由调用方先 `plan_evict` 腾位(不许悄悄超发);
/// 2. **零 I/O**:本类型不碰文件系统 —— 路径只算不写(计划面);
/// 3. **可恢复**:`adopt` 把目录里的既有内容回填成账(惰性读回)。
pub struct DiskTier<K = ChainHash> {
    root: PathBuf,
    block_bytes: usize,
    /// 本层上限；共享档 = 两个账域总池（真实占用由 `shared` 记）。
    budget_bytes: usize,
    /// **跨账域共享预算**（`None` = 本层独占的旧式预算）。
    shared: Option<SharedTierBudgetRef>,
    resident: BTreeMap<K, DiskEntry>,
    used: usize,
    tick: u64,
    evicted_bytes: u64,
}

impl<K: DiskKey> DiskTier<K> {
    /// 构造(不碰盘;`root` 只作路径前缀 —— 目录创建/扫描归 engine)。
    #[allow(dead_code)] // 公开面收窄后仅单测/内部诊断使用
    pub fn new(
        root: impl Into<PathBuf>,
        block_bytes: usize,
        budget_bytes: usize,
    ) -> StoreResult<Self> {
        if block_bytes == 0 {
            return Err(StoreError::Invariant("磁盘层块字节为 0".into()));
        }
        if budget_bytes != 0 && budget_bytes < block_bytes {
            return Err(StoreError::Budget(format!(
                "磁盘层预算 {budget_bytes} 装不下单块 {block_bytes}(按块粒度对齐)"
            )));
        }
        Ok(Self {
            root: root.into(),
            block_bytes,
            budget_bytes,
            shared: None,
            resident: BTreeMap::new(),
            used: 0,
            tick: 0,
            evicted_bytes: 0,
        })
    }

    /// **共享档构造**：`budget_bytes` = 两个账域总池；本层不再单独切分。
    pub(crate) fn new_shared(
        root: impl Into<PathBuf>,
        block_bytes: usize,
        shared: SharedTierBudgetRef,
    ) -> StoreResult<Self> {
        if block_bytes == 0 {
            return Err(StoreError::Invariant("磁盘层块字节为 0".into()));
        }
        let budget_bytes = shared
            .lock()
            .map_err(|_| StoreError::Invariant("共享层预算锁中毒".into()))?
            .total_bytes();
        // 共享档允许“本账域单块 > 总池”（该账域永远借不到，但另一个账域仍可用）。
        Ok(Self {
            root: root.into(),
            block_bytes,
            budget_bytes,
            shared: Some(shared),
            resident: BTreeMap::new(),
            used: 0,
            tick: 0,
            evicted_bytes: 0,
        })
    }

    /// 内容目录(engine 创建/扫描用)。
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// 单块字节。
    pub fn block_bytes(&self) -> usize {
        self.block_bytes
    }

    /// 本层上限(0 = 关层；共享档 = 两个账域总池)。
    pub fn budget_bytes(&self) -> usize {
        self.budget_bytes
    }

    /// 共享预算句柄（`None` = 本层独占）。
    pub(crate) fn shared_budget(&self) -> Option<&SharedTierBudgetRef> {
        self.shared.as_ref()
    }

    /// 是否关层。
    pub(crate) fn is_disabled(&self) -> bool {
        self.budget_bytes == 0
    }

    /// 驻留字节(账)。
    pub fn used_bytes(&self) -> usize {
        self.used
    }

    /// 驻留条数。
    pub(crate) fn resident_count(&self) -> usize {
        self.resident.len()
    }

    /// 还能装几个块。共享预算锁中毒 ⇒ `Invariant` 上抛（F7，不回退本地口径）。
    pub fn free_slots(&self) -> StoreResult<usize> {
        if self.is_disabled() {
            return Ok(0);
        }
        let available = match self.shared.as_ref() {
            Some(b) => b
                .lock()
                .map_err(|_| StoreError::Invariant("共享层预算锁中毒".into()))?
                .available_bytes(),
            None => self.budget_bytes.saturating_sub(self.used),
        };
        Ok(available / self.block_bytes)
    }

    /// 累计驱逐字节(报告面)。
    #[allow(dead_code)]
    pub fn evicted_bytes(&self) -> u64 {
        self.evicted_bytes
    }

    /// 一条现在在哪(不在账 = `None`)。
    pub(crate) fn path_of(&self, key: K) -> Option<&Path> {
        self.resident.get(&key).map(|e| e.path.as_path())
    }

    /// 是否在账。
    pub fn contains(&self, key: K) -> bool {
        self.resident.contains_key(&key)
    }

    /// 驻留键(诊断/报告)。
    pub(crate) fn resident_keys(&self) -> Vec<K> {
        self.resident.keys().copied().collect()
    }

    /// 最终文件名(纯计算;engine 扫描时同源 —— 只有一处规则)。
    pub fn file_name(&self, key: K) -> String {
        format!("{}.bin", key.stem())
    }

    /// 中间文件名(先写它 + rename ⇒ 崩溃不留半块)。
    pub(crate) fn tmp_name(&self, key: K) -> String {
        format!("{}.bin.tmp", key.stem())
    }

    /// 最终路径。
    pub(crate) fn path_for(&self, key: K) -> PathBuf {
        self.root.join(self.file_name(key))
    }

    /// **文件名 → 键**(启动扫描;不认识 = `None`)。
    #[allow(dead_code)] // 公开面走 kv/snap_disk_key_of_file
    pub fn key_of_file(name: &str) -> Option<K> {
        name.strip_suffix(".bin").and_then(K::parse_stem)
    }

    /// **启动扫描回填**(engine 读完目录后调用):把既有内容登记成账。
    ///
    /// 校验(逐条;不符 = 进 `skipped`,**不静默**):
    /// - 大小 ≠ 单块字节(半块/异形—— 写盘是原子 rename,出现即为外来物/破损);
    /// - 超预算(按扫描序装,装不下 = 隔离:配额是硬约束);
    /// - 重复键(后到者隔离)。
    pub fn adopt(&mut self, entries: Vec<(K, PathBuf, usize)>) -> AdoptReport {
        self.adopt_with(entries, true)
    }

    /// **boot 档:不按预算裁**(2026-11-01)。
    ///
    /// 预算在 adopt 期按**扫描序**裁会留下任意子集 —— 而链只能从**根**连续匹配
    /// ⇒ 一旦根块被裁掉,整条链就重建不出来(实测:配置调小后 `重建 0 链`)。
    /// 所以 boot 期先全量入账(允许 `used > budget`),等索引重建完再做
    /// **带保护集的配额对账**(删尾部、保前缀),然后 `commit_evict` 回账。
    pub(crate) fn adopt_with(
        &mut self,
        entries: Vec<(K, PathBuf, usize)>,
        enforce_budget: bool,
    ) -> AdoptReport {
        let mut rep = AdoptReport::default();
        for (key, path, bytes) in entries {
            if bytes != self.block_bytes {
                rep.skipped.push((
                    path,
                    format!("大小不符:{} ≠ 单块 {}", bytes, self.block_bytes),
                ));
                continue;
            }
            if self.resident.contains_key(&key) {
                rep.skipped
                    .push((path, "重复键(同内容身份出现两次)".into()));
                continue;
            }
            if let Some(shared) = self.shared.as_ref() {
                let reserved = shared
                    .lock()
                    .map_err(|_| StoreError::Invariant("共享层预算锁中毒".into()))
                    .and_then(|mut g| {
                        if enforce_budget {
                            if g.try_reserve(bytes) {
                                Ok(())
                            } else {
                                Err(StoreError::Exhausted(format!(
                                    "共享磁盘层超预算:装不下 {bytes}B"
                                )))
                            }
                        } else {
                            g.reserve_unchecked(bytes)
                        }
                    });
                if let Err(e) = reserved {
                    rep.skipped.push((path, format!("共享预算:{e}")));
                    continue;
                }
            } else if enforce_budget && !self.is_disabled() && self.used + bytes > self.budget_bytes
            {
                rep.skipped.push((
                    path,
                    format!("超预算:{}+{} > {}", self.used, bytes, self.budget_bytes),
                ));
                continue;
            }
            self.tick += 1;
            let last_use = self.tick;
            self.used += bytes;
            self.resident.insert(
                key,
                DiskEntry {
                    path,
                    bytes,
                    last_use,
                },
            );
            rep.adopted += 1;
            rep.bytes += bytes;
        }
        rep
    }

    /// **溢写计划**(纯 host):要写哪、能不能写。
    ///
    /// 关层/越界 = **响亮拒**(调用方应先 `plan_evict`;不许静默降级成"丢内容")。
    /// 已在账 ⇒ 幂等返回(覆盖写;调用方仍走 tmp+rename)。
    pub fn plan_spill(&self, key: K) -> StoreResult<SpillPlanOf<K>> {
        if self.is_disabled() {
            return Err(StoreError::Exhausted(
                "磁盘层已关闭(disk_pool_size = 0)".into(),
            ));
        }
        let bytes = self.block_bytes;
        if !self.resident.contains_key(&key) {
            if let Some(shared) = self.shared.as_ref() {
                let available = shared
                    .lock()
                    .map_err(|_| StoreError::Invariant("共享层预算锁中毒".into()))?
                    .available_bytes();
                if available < bytes {
                    return Err(StoreError::Exhausted(format!(
                        "共享磁盘层越界:余 {available}B < {bytes}B(先 plan_evict 腾位,或调大 disk_pool_size)"
                    )));
                }
            } else if self.used + bytes > self.budget_bytes {
                return Err(StoreError::Exhausted(format!(
                    "磁盘层越界:{}+{} > {}(先 plan_evict 腾位,或调大 disk_pool_size)",
                    self.used, bytes, self.budget_bytes
                )));
            }
        }
        Ok(SpillPlanOf {
            key,
            tmp: self.root.join(self.tmp_name(key)),
            path: self.path_for(key),
            bytes,
        })
    }

    /// **落账（按 key；路径由账本按同一规则重建）**。调用方已把内容写到对应 `path`。
    pub fn commit_spill_key(&mut self, key: K) -> StoreResult<()> {
        let plan = SpillPlanOf {
            key,
            tmp: PathBuf::new(),
            path: self.path_for(key),
            bytes: self.block_bytes,
        };
        self.commit_spill(&plan)
    }

    /// **落账**(调用方已把内容写到 `path`)。幂等(同键覆盖只触达)。
    pub fn commit_spill(&mut self, plan: &SpillPlanOf<K>) -> StoreResult<()> {
        if plan.bytes != self.block_bytes {
            return Err(StoreError::Invariant(format!(
                "溢写计划字节 {} ≠ 单块 {}",
                plan.bytes, self.block_bytes
            )));
        }
        self.tick += 1;
        let last_use = self.tick;
        match self.resident.get_mut(&plan.key) {
            Some(e) => {
                e.last_use = last_use;
                e.path = plan.path.clone();
            }
            None => {
                if let Some(shared) = self.shared.as_ref() {
                    let ok = shared
                        .lock()
                        .map_err(|_| StoreError::Invariant("共享层预算锁中毒".into()))?
                        .try_reserve(plan.bytes);
                    if !ok {
                        return Err(StoreError::Exhausted(format!(
                            "共享磁盘层越界(commit 重验):装不下 {}B",
                            plan.bytes
                        )));
                    }
                } else if !self.is_disabled() && self.used + plan.bytes > self.budget_bytes {
                    return Err(StoreError::Exhausted(format!(
                        "磁盘层越界(commit 重验):{}+{} > {}",
                        self.used, plan.bytes, self.budget_bytes
                    )));
                }
                self.used += plan.bytes;
                self.resident.insert(
                    plan.key,
                    DiskEntry {
                        path: plan.path.clone(),
                        bytes: plan.bytes,
                        last_use,
                    },
                );
            }
        }
        Ok(())
    }

    /// **重挂计划**(前缀无感删除的盘层半):`(旧路径, 新路径)`。
    ///
    /// store 侧**零 I/O**:真正的 `rename` 由 engine 的阻塞池做
    /// (`disk_io::rename_block`),回执后 [`Self::commit_rekey`] 改账。
    /// 响亮拒:`old` 不在账 / `new` 已在账(不许覆盖)。
    pub(crate) fn plan_rekey(&self, old: K, new: K) -> StoreResult<(PathBuf, PathBuf)> {
        if self.resident.contains_key(&new) {
            return Err(StoreError::Invariant(format!(
                "盘层重挂:{new:?} 已在账(不许覆盖)"
            )));
        }
        if !self.resident.contains_key(&old) {
            return Err(StoreError::Unknown(format!("盘层重挂:{old:?} 不在账")));
        }
        Ok((self.path_for(old), self.path_for(new)))
    }

    /// **重挂落账**(`rename` 成功后):同一条内容换键,字节数不变。
    ///
    /// 目标键若在计划与回执之间被别人登记 ⇒ 拒,并把旧条目**原样放回**
    /// (不留半改的账)。
    pub(crate) fn commit_rekey(&mut self, old: K, new: K) -> StoreResult<()> {
        let e = self
            .resident
            .remove(&old)
            .ok_or_else(|| StoreError::Unknown(format!("盘层重挂落账:{old:?} 不在账")))?;
        if self.resident.contains_key(&new) {
            self.resident.insert(old, e);
            return Err(StoreError::Invariant(format!(
                "盘层重挂落账:{new:?} 已在账"
            )));
        }
        self.tick += 1;
        self.resident.insert(
            new,
            DiskEntry {
                path: self.path_for(new),
                last_use: self.tick,
                ..e
            },
        );
        Ok(())
    }

    /// **回填计划**(读盘由调用方做;不在账 = 响亮拒)。
    pub(crate) fn plan_fill(&self, key: K) -> StoreResult<FillPlanOf<K>> {
        let e = self
            .resident
            .get(&key)
            .ok_or_else(|| StoreError::Unknown(format!("{key:?} 不在磁盘层")))?;
        Ok(FillPlanOf {
            key,
            path: e.path.clone(),
            bytes: e.bytes,
        })
    }

    /// **读回完成**(触达;**不删条目** —— 磁盘是权威副本,见模块头注)。
    pub(crate) fn commit_fill(&mut self, key: K) -> StoreResult<()> {
        self.touch(key)
    }

    /// 触达(命中/回填时更新新鲜度)。
    pub fn touch(&mut self, key: K) -> StoreResult<()> {
        self.tick += 1;
        let last_use = self.tick;
        let e = self
            .resident
            .get_mut(&key)
            .ok_or_else(|| StoreError::Unknown(format!("{key:?} 不在磁盘层")))?;
        e.last_use = last_use;
        Ok(())
    }

    /// **驱逐计划**(纯 host;最老在前,`protect` 绝不入列)。
    pub fn plan_evict(&self, need_bytes: usize, protect: &[K]) -> DiskEvictPlanOf<K> {
        self.plan_evict_where(need_bytes, protect, |_| true)
    }

    /// **按调用方给定顺序驱逐**（快照专用淘汰序：Transient → History 均匀/
    /// 稀疏 → Tail 旧边界先 → Fork；不是盘层 resident LRU）。
    pub(crate) fn plan_evict_ordered<F>(
        &self,
        need_bytes: usize,
        order: &[K],
        allow: F,
    ) -> DiskEvictPlanOf<K>
    where
        F: Fn(&K) -> bool,
    {
        let mut plan = DiskEvictPlanOf::default();
        for k in order {
            if plan.freed_bytes >= need_bytes {
                break;
            }
            if !allow(k) {
                continue;
            }
            if let Some(e) = self.resident.get(k) {
                plan.victims.push((*k, e.path.clone()));
                plan.freed_bytes += e.bytes;
            }
        }
        plan
    }

    /// **带谓词的驱逐计划**（session 感知策略用；`allow` = 可入列）。
    pub(crate) fn plan_evict_where<F>(
        &self,
        need_bytes: usize,
        protect: &[K],
        allow: F,
    ) -> DiskEvictPlanOf<K>
    where
        F: Fn(&K) -> bool,
    {
        let mut cands: Vec<(K, u64)> = self
            .resident
            .iter()
            .filter(|(k, _)| !protect.contains(k) && allow(k))
            .map(|(k, e)| (*k, e.last_use))
            .collect();
        cands.sort_by_key(|(_, t)| *t);
        let mut plan = DiskEvictPlanOf::default();
        for (k, _) in cands {
            if plan.freed_bytes >= need_bytes {
                break;
            }
            if let Some(e) = self.resident.get(&k) {
                plan.victims.push((k, e.path.clone()));
                plan.freed_bytes += e.bytes;
            }
        }
        plan
    }

    /// **出账**(调用方已删文件)。返回释放字节。
    pub(crate) fn commit_evict(&mut self, keys: &[K]) -> usize {
        let mut freed = 0usize;
        for k in keys {
            if let Some(e) = self.resident.remove(k) {
                self.used = self.used.saturating_sub(e.bytes);
                if let Some(shared) = self.shared.as_ref() {
                    match shared.lock() {
                        Ok(mut g) => {
                            if let Err(err) = g.release(e.bytes) {
                                owl_shared::log_warn!(
                                    "store",
                                    "磁盘层共享预算释放失败({}B):{err}",
                                    e.bytes
                                );
                            }
                        }
                        Err(_) => owl_shared::log_warn!(
                            "store",
                            "磁盘层共享预算释放失败:锁中毒({}B)",
                            e.bytes
                        ),
                    }
                }
                freed += e.bytes;
                self.evicted_bytes += e.bytes as u64;
            }
        }
        freed
    }

    /// 报告(诊断面)。
    pub fn stats(&self) -> DiskStats {
        DiskStats {
            root: self.root.display().to_string(),
            budget_bytes: self.budget_bytes,
            used_bytes: self.used,
            entries: self.resident.len(),
            evicted_bytes: self.evicted_bytes,
        }
    }
}

/// 磁盘层报告。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DiskStats {
    /// 内容目录。
    pub root: String,
    /// 配额(0 = 关层)。
    pub budget_bytes: usize,
    /// 账上驻留字节。
    pub used_bytes: usize,
    /// 账上条数。
    pub entries: usize,
    /// 累计驱逐字节。
    pub evicted_bytes: u64,
}

#[cfg(test)]
mod tests {
    use super::*;

    const BLK: usize = 1 << 20;

    fn tier(budget: usize) -> DiskTier<ChainHash> {
        DiskTier::new("/tmp/owl-disk-test", BLK, budget).expect("构造")
    }

    #[test]
    fn file_names_round_trip_per_domain() {
        let c = ChainHash::new(0xDEAD_BEEF);
        assert_eq!(c.stem(), "kv-00000000deadbeef");
        assert_eq!(ChainHash::parse_stem(&c.stem()), Some(c));
        assert_eq!(
            DiskTier::<ChainHash>::key_of_file("kv-00000000deadbeef.bin"),
            Some(c)
        );
        assert_eq!(
            DiskTier::<ChainHash>::key_of_file("kv-00000000deadbeef.bin.tmp"),
            None
        );
        let s = SnapKey::at_boundary(ChainHash::new(7));
        assert_eq!(s.stem(), "snap-0000000000000007");
        assert_eq!(
            DiskTier::<SnapKey>::key_of_file("snap-0000000000000007.bin"),
            Some(s)
        );
        // 账域前缀不串(kv 文件不能被 snap 层解析)
        assert_eq!(
            DiskTier::<SnapKey>::key_of_file("kv-0000000000000007.bin"),
            None
        );
    }

    /// **重挂**(前缀无感删除的盘层半):计划给路径、落账换键;字节不变。
    #[test]
    fn rekey_plans_paths_and_moves_the_account() {
        let mut d = tier(2 * BLK);
        let a = ChainHash::new(1);
        let b = ChainHash::new(2);
        assert!(
            matches!(d.plan_rekey(a, b), Err(StoreError::Unknown(_))),
            "不在账 ⇒ 拒"
        );
        let p = d.plan_spill(a).expect("计划");
        d.commit_spill(&p).expect("落账");
        let (from, to) = d.plan_rekey(a, b).expect("重挂计划");
        assert!(from.ends_with(d.file_name(a)), "旧路径按旧键算出:{from:?}");
        assert!(to.ends_with(d.file_name(b)), "新路径按新键算出:{to:?}");
        d.commit_rekey(a, b).expect("重挂落账");
        assert!(!d.contains(a), "旧键消失");
        assert_eq!(
            d.path_of(b),
            Some(d.path_for(b).as_path()),
            "新键拿到内容路径"
        );
        assert_eq!(d.used_bytes(), BLK, "字节随账走(没有复制)");
        assert_eq!(d.resident_count(), 1);
        // 目标已在账 ⇒ 计划与落账都拒(不许覆盖)
        let p2 = d.plan_spill(a).expect("再写回旧键");
        d.commit_spill(&p2).expect("落账");
        assert!(matches!(d.plan_rekey(a, b), Err(StoreError::Invariant(_))));
        assert!(matches!(
            d.commit_rekey(a, b),
            Err(StoreError::Invariant(_))
        ));
        assert!(d.contains(a) && d.contains(b), "拒绝不许半改");
    }

    #[test]
    fn disabled_tier_rejects_spill_loudly() {
        let d = tier(0);
        assert!(d.is_disabled());
        assert!(matches!(
            d.plan_spill(ChainHash::new(1)),
            Err(StoreError::Exhausted(_))
        ));
    }

    #[test]
    fn budget_is_enforced_and_evict_plan_is_lru() {
        let mut d = tier(2 * BLK);
        for i in 1..=2u64 {
            let p = d.plan_spill(ChainHash::new(i)).expect("计划");
            d.commit_spill(&p).expect("落账");
        }
        // 第三块:越界 ⇒ 响亮拒
        assert!(matches!(
            d.plan_spill(ChainHash::new(3)),
            Err(StoreError::Exhausted(_))
        ));
        // 触达 1(它变新)⇒ 最老 = 2
        d.touch(ChainHash::new(1)).expect("触达");
        let plan = d.plan_evict(BLK, &[]);
        assert_eq!(plan.victims.len(), 1);
        assert_eq!(plan.victims[0].0, ChainHash::new(2), "最老先出");
        assert_eq!(plan.freed_bytes, BLK);
        let freed = d.commit_evict(&[plan.victims[0].0]);
        assert_eq!(freed, BLK);
        assert_eq!(d.used_bytes(), BLK);
        assert_eq!(d.evicted_bytes(), BLK as u64);
        // 腾位后第三块能装
        let p = d.plan_spill(ChainHash::new(3)).expect("腾位后可写");
        d.commit_spill(&p).expect("落账");
        assert_eq!(d.resident_count(), 2);
    }

    #[test]
    fn protect_wins_over_evict_plan() {
        let mut d = tier(3 * BLK);
        for i in 1..=3u64 {
            let p = d.plan_spill(ChainHash::new(i)).expect("计划");
            d.commit_spill(&p).expect("落账");
        }
        let plan = d.plan_evict(usize::MAX, &[ChainHash::new(1), ChainHash::new(2)]);
        assert_eq!(plan.victims.len(), 1, "只动未被 protect 的");
        assert_eq!(plan.victims[0].0, ChainHash::new(3));
    }

    /// **启动回加载**:扫描回填账;大小不符/超预算/重复 = **隔离并列出**(不静默)。
    #[test]
    fn adopt_restores_ledger_and_isolates_bad_entries() {
        let mut d = tier(2 * BLK);
        let rep = d.adopt(vec![
            (
                ChainHash::new(1),
                PathBuf::from("/tmp/owl-disk-test/kv-0000000000000001.bin"),
                BLK,
            ),
            (
                ChainHash::new(2),
                PathBuf::from("/tmp/owl-disk-test/kv-0000000000000002.bin"),
                BLK,
            ),
            // 半块(崩在 rename 前的残件不该出现;出现即隔离)
            (
                ChainHash::new(3),
                PathBuf::from("/tmp/owl-disk-test/kv-0000000000000003.bin"),
                BLK / 2,
            ),
            // 超预算(配额是硬约束)
            (
                ChainHash::new(4),
                PathBuf::from("/tmp/owl-disk-test/kv-0000000000000004.bin"),
                BLK,
            ),
            // 重复键
            (
                ChainHash::new(1),
                PathBuf::from("/tmp/owl-disk-test/dup.bin"),
                BLK,
            ),
        ]);
        assert_eq!(rep.adopted, 2);
        assert_eq!(rep.bytes, 2 * BLK);
        assert_eq!(rep.skipped.len(), 3, "{:?}", rep.skipped);
        assert!(!rep.is_clean());
        assert_eq!(d.used_bytes(), 2 * BLK);
        // 隔离的条目**不入账** ⇒ 后续 plan 也看不见
        assert!(d.plan_fill(ChainHash::new(3)).is_err());
    }

    /// **回填 = 触达,不删条目**(磁盘是权威副本);随后还能再逐回磁盘。
    #[test]
    fn fill_keeps_the_disk_copy() {
        let mut d = tier(4 * BLK);
        let p = d.plan_spill(ChainHash::new(9)).expect("计划");
        d.commit_spill(&p).expect("落账");
        d.commit_fill(ChainHash::new(9)).expect("读回");
        assert!(d.contains(ChainHash::new(9)), "读回后磁盘副本仍在");
        assert_eq!(d.used_bytes(), BLK);
        // 幂等:重复溢写同键不重复计账
        let p2 = d.plan_spill(ChainHash::new(9)).expect("再写");
        d.commit_spill(&p2).expect("落账");
        assert_eq!(d.used_bytes(), BLK, "同键覆盖不重复记账");
        assert_eq!(d.resident_count(), 1);
    }

    /// 2026-11-18 共享盘池：KV 与快照两个账域吃同一本预算，合计不得超发。
    #[test]
    fn shared_budget_is_one_pool_across_kv_and_snap() {
        let shared = crate::tier::shared_budget::SharedTierBudget::new(2 * BLK);
        let mut kv =
            DiskTier::<ChainHash>::new_shared("/tmp/owl-disk-shared-kv", BLK, shared.clone())
                .expect("KV 盘");
        let mut snap = DiskTier::<SnapKey>::new_shared("/tmp/owl-disk-shared-snap", BLK, shared)
            .expect("快照盘");
        let p = kv.plan_spill(ChainHash::new(1)).expect("KV 计划");
        kv.commit_spill(&p).expect("KV 落账");
        let k = SnapKey::at_boundary(ChainHash::new(2));
        let p = snap.plan_spill(k).expect("快照计划");
        snap.commit_spill(&p).expect("快照落账");
        assert_eq!(
            kv.free_slots().expect("盘空闲槽"),
            0,
            "两个账域合计吃满总池"
        );
        assert_eq!(
            snap.free_slots().expect("盘空闲槽"),
            0,
            "两个账域合计吃满总池"
        );
        assert!(
            snap.plan_spill(SnapKey::at_boundary(ChainHash::new(3)))
                .is_err(),
            "总池满 ⇒ 任一个账域都不得超发"
        );
    }
}


/// **KV checkpoint 的 store 侧计划**（store 出层/连续性，engine 只做 I/O）。
///
/// `chain` = 从根到本次可落盘前缀的**连续**链（含之前已在盘上的块）；
/// `dev` / `host` = 本次还要复制的块（源层）。盘上-only 不会进 `host`，
/// 也不会被误判成可从宿主复制 —— tier 真相只在 store 一处。
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct KvCheckpointPlan {
    /// 连续前缀链（到本次写完的块为止；供快照逐边界落盘）。
    pub chain: Vec<ChainHash>,
    /// 本次需从设备 D2H 复制的块。
    pub dev: Vec<ChainHash>,
    /// 本次需从宿主 clone 字节的块（必有宿主内容）。
    pub host: Vec<ChainHash>,
    /// 盘层单块字节。
    pub block_bytes: usize,
    /// `chain` 开头已经在盘上的块数（本次从这之后开始写）。
    pub already_on_disk: usize,
}

/// **盘上链索引重建报告**(S6.1;boot)。
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AdoptChainsReport {
    /// 成功重建的链数。
    pub chains: usize,
    /// 成功重建的块数。
    pub blocks: usize,
    /// 被跳过的链(原因;**不静默**)。
    pub skipped: Vec<(String, String)>,
    /// 被截断的链(原块数, 重建块数)—— 盘上内容只覆盖前缀。
    pub truncated: Vec<(String, usize)>,
    /// **重建真正用到的块身份**(engine 据此清理盘上的孤儿内容 —— 没被任何
    /// 重建链引用的内容文件占配额且永远用不上)。
    pub kept: Vec<ChainHash>,
}

/// **磁盘接线回执**(boot;engine 建目录 / 扫盘 / 报告用)。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DiskAttach {
    /// KV 块账房内容目录。
    pub kv_root: std::path::PathBuf,
    /// 状态快照域内容目录。
    pub snap_root: std::path::PathBuf,
    /// KV 块账房可容块数。
    pub kv_slots: usize,
    /// 状态快照域可容快照数。
    pub snap_slots: usize,
}
