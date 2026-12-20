//! 宿主层(vLLM 式 CPU 卸载层的形态):**页可换出的宿主存储 + 有界池**。
//!
//! 三条形态律(对齐 vLLM 的 CPU KV cache):
//! 1. **宿主内容不 pin**(pageable `Vec<u8>`):pin 只用在*搬运途中*的暂存租约上
//!    (vLLM 同款:CPU cache 是普通内存,传输走 pinned staging)⇒ RAM 可被内核回收/换出;
//!    **但分配带大页提示**(2026-10-19):pageable 的代价是首次写逐页缺页 ——
//!    159 MiB 的 4 KiB 缺页 ≈ 80 ms(≈2 GB/s)而 2 MiB 大页 ≈ 12 ms ⇒ 这是"快照
//!    下沉一条 ≈100 ms"的主因。提示不是 pin(仍可换出/回收),见 `HostBlock::zeroed`。
//! 2. **容量显式有界**(`budget_bytes`,0 = 关层):越界 = **响亮拒**,
//!    由驱逐序(策略对象)决定谁先让位 —— 不许悄悄超发(C4 风险条款);
//! 3. **缓冲复用**:小块池(free list)吸收 churn;`evict` 真的把内容还掉
//!    (超出 `free_cap` 的缓冲直接 drop ⇒ RAM 真释放,不留影)。
//!
//! 本文件只做**账与容器**(方法自肃);真搬运(`dtoh`/`upload_pinned`)在
//! **engine 的 `io::moves`** 执行 —— store 只描述（`SwapPiece`/`SlotTable`），
//! 见 `arch.md` 律⑦ 与 2026-11-18 S1 边界裁决。

use std::collections::BTreeMap;

use owl_iface::contract::{ConnSlot, Connector, ModelError};

use crate::utils::error::{StoreError, StoreResult};
use crate::utils::id::{ChainHash, SnapKey};
use crate::tier::shared_budget::SharedTierBudgetRef;

/// 宿主层的一块存储(pageable;大小 = 逻辑块字节)。
///
/// **分配带大页提示**(2026-10-19;§9.1(6)b):块第一次被**写**时内核逐页缺页,
/// 159 MiB 的 4 KiB 缺页(4 万次)≈ **80 ms**(≈2 GB/s,实测),而 2 MiB 大页 ≈ **12 ms**
/// —— 这就是"快照下沉一条 ≈100 ms"的主因(实测 = 大页冷写 + DMA)。
/// 内核 THP 姿态在本机 = `[madvise]` ⇒ 必须显式申请;提示失败**不影响正确性**
/// (只是回到 4 KiB 缺页速度),故不阻断、只一次性可见告知。
#[derive(Debug)]
pub struct HostBlock {
    bytes: Vec<u8>,
    /// 大页提示是否生效(可观测面:失败 = 冷写回到 4 KiB 缺页速度;
    /// 纠错/报告靠它 —— 不许静默吞掉)。
    hugepage: bool,
    /// 共享层预算句柄（`None` = 本地预算/未绑定）。
    budget: Option<SharedTierBudgetRef>,
    /// 本块字节是否已计入共享预算（Drop 时按此释放）。
    accounted: bool,
}

/// 大页提示:把 `bytes` 的 **2 MiB 对齐内区间**申请为 THP(边缘不足一页的段
/// 不碰 —— `madvise` 要求区间对齐,部分页会 EINVAL)。
/// 返回 `Err(os error)` = 提示没生效(调用方自行决定报不报)。
#[cfg(target_os = "linux")]
fn hint_hugepage(bytes: &mut [u8]) -> std::io::Result<()> {
    const HP: usize = 2 << 20;
    let base = bytes.as_mut_ptr() as usize;
    let lo = (base + HP - 1) & !(HP - 1);
    let hi = (base + bytes.len()) & !(HP - 1);
    if hi <= lo {
        return Ok(()); // 块 < 一页大页:没东西可提示(小 KV 块走这条路)
    }
    // SAFETY（F9）：
    // - `lo` 向上、`hi` 向下对齐到 2 MiB，且 `hi > lo`（上面已排除空区间），
    //   故 `base <= lo < hi <= base + len`：区间整体落在 `bytes` 之内；
    // - `bytes` 是调用方独占的 `&mut [u8]`，该映射在本调用期间有效且未被别处别名；
    // - `MADV_HUGEPAGE` 只改变页面的 THP 策略，不改内容、不解除映射。
    let r = unsafe { libc::madvise(lo as *mut libc::c_void, hi - lo, libc::MADV_HUGEPAGE) };
    if r == 0 {
        Ok(())
    } else {
        Err(std::io::Error::last_os_error())
    }
}

#[cfg(not(target_os = "linux"))]
fn hint_hugepage(_bytes: &mut [u8]) -> std::io::Result<()> {
    Ok(())
}

impl HostBlock {
    /// 零填构造(大小 = 逻辑块字节)。大页提示失败 ⇒ **记在块上**
    /// ([`Self::hugepage`]),由 [`HostTier::hint_failures`] 汇总上报 ——
    /// 不阻断(提示只影响速度,不影响内容/正确性),但**不静默**。
    pub fn zeroed(len: usize) -> Self {
        let bytes = vec![0u8; len];
        let mut me = Self {
            bytes,
            hugepage: false,
            budget: None,
            accounted: false,
        };
        // **先并行落实页，再给 THP 提示**（2026-12-19 现场）：
        // `vec![0; len]` 只拿零页映射，首次 D2H 写会逐页缺页。4 KiB 逐页
        // 触碰单线程 159 MiB ≈ 78 ms；8 线程并行 ≈ 14 ms。**顺序不能反**：
        // THP=`madvise` + `defrag=madvise` 的机器上先 `MADV_HUGEPAGE` 再首写，
        // 缺页会同步触发 compaction，实测 159 MiB 放大到 0.4~1.6 s；
        // 页已落实后再给提示，后续写只付 ~10 ms memcpy 带宽。
        me.prefault();
        me.hugepage = hint_hugepage(&mut me.bytes).is_ok();
        me
    }

    /// **批量落实页**（见 `zeroed` 的注释）：`MADV_POPULATE_WRITE` 优先，
    /// 失败回落 `prefault()`（4 KiB 逐页触碰）。
    pub fn prefault_bulk(&mut self) -> usize {
        const MADV_POPULATE_WRITE: libc::c_int = 23;
        const PAGE: usize = 4096;
        if self.bytes.is_empty() {
            return 0;
        }
        let base = self.bytes.as_mut_ptr() as usize;
        // `madvise` 要求页对齐区间；Vec 指针只保证对齐到元素，旧代码把
        // 非对齐区间直接传入 => EINVAL 静默回落。这里向内对齐后再批量落实；
        // 边缘不足一页的零头由后续 D2H 首写补缺（至多两页）。
        let lo = (base + PAGE - 1) & !(PAGE - 1);
        let hi = (base + self.bytes.len()) & !(PAGE - 1);
        if hi > lo {
            let r =
                unsafe { libc::madvise(lo as *mut libc::c_void, hi - lo, MADV_POPULATE_WRITE) };
            if r == 0 {
                return self.bytes.len().div_ceil(PAGE);
            }
        }
        self.prefault()
    }

    /// **从已有字节构造**(磁盘读回 / 溢写回滚用:内容已在,无需再零填)。
    ///
    /// 大页提示不适用(内存来自 `Vec` 的既有分配);`hugepage` 记 `false`
    /// ⇒ 报告面的 `hint_failures` 不该被这条计入,故本构造**不**自报失败。
    pub fn from_bytes(bytes: Vec<u8>) -> Self {
        Self {
            bytes,
            hugepage: false,
            budget: None,
            accounted: false,
        }
    }

    /// **预触碰页**：把匿名零页真正落到物理页（首次写会分配页）。
    ///
    /// `vec![0; len]` 只拿到零页映射；第一次 D2H/宿主拷贝才逐页缺页。
    /// 159 MiB 的 4 KiB 冷写实测约 80 ms，内存压力下会放大到秒级；
    /// 在 boot/idle 先把页落实，prefill 关键路径就只剩拷贝。
    ///
    /// 返回触碰的页数（诊断面；不承诺 4 KiB 是系统页大小，仅按常见粒度）。
    pub fn prefault(&mut self) -> usize {
        const PAGE: usize = 4096;
        let pages = self.bytes.len().div_ceil(PAGE);
        if pages == 0 {
            return 0;
        }
        let threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .clamp(1, 8)
            .min(pages);
        if threads <= 1 || self.bytes.len() < (1 << 20) {
            for page in self.bytes.chunks_mut(PAGE) {
                page[0] = 0;
            }
            return pages;
        }
        // 分段长度按页对齐，保证每个 worker 从同一页偏移开始逐页触碰。
        let chunk = self
            .bytes
            .len()
            .div_ceil(threads)
            .next_multiple_of(PAGE)
            .max(PAGE);
        std::thread::scope(|sc| {
            for part in self.bytes.chunks_mut(chunk) {
                sc.spawn(move || {
                    for page in part.chunks_mut(PAGE) {
                        page[0] = 0;
                    }
                });
            }
        });
        pages
    }

    /// **绑定共享预算并预留本块字节**（新分配 / 从外部字节装入时用）。
    ///
    /// 已经计过账的块再绑 = 不变量违反（会双算）。
    pub fn attach_budget(&mut self, budget: SharedTierBudgetRef) -> StoreResult<()> {
        if self.accounted {
            return Err(StoreError::Invariant(
                "宿主块已计入共享预算,不许重复绑定".into(),
            ));
        }
        let ok = budget
            .lock()
            .map_err(|_| StoreError::Invariant("共享层预算锁中毒".into()))?
            .try_reserve(self.bytes.len());
        if !ok {
            return Err(StoreError::Exhausted(format!(
                "共享宿主层越界:装不下单块 {}B",
                self.bytes.len()
            )));
        }
        self.budget = Some(budget);
        self.accounted = true;
        Ok(())
    }

    /// **预算已由调用方预留**，只把句柄挂上（不重复 reserve）。
    fn bind_reserved_budget(&mut self, budget: SharedTierBudgetRef) -> StoreResult<()> {
        if self.accounted {
            return Err(StoreError::Invariant(
                "宿主块已计入共享预算,不许重复绑定".into(),
            ));
        }
        self.budget = Some(budget);
        self.accounted = true;
        Ok(())
    }

    /// 本块是否已计入共享预算。
    pub fn is_accounted(&self) -> bool {
        self.accounted
    }

    /// 释放本块的共享预算（可重复调用；第二次是 no-op）。
    pub fn release_budget(&mut self) {
        if !self.accounted {
            return;
        }
        let Some(budget) = self.budget.take() else {
            self.accounted = false;
            return;
        };
        match budget.lock() {
            Ok(mut g) => {
                if let Err(e) = g.release(self.bytes.len()) {
                    owl_shared::log_warn!(
                        "store",
                        "宿主块预算释放失败({}B):{e}(账目已失守,继续释放内存)",
                        self.bytes.len()
                    );
                }
            }
            Err(_) => {
                owl_shared::log_warn!("store", "宿主块预算释放失败:锁中毒({}B)", self.bytes.len())
            }
        }
        self.accounted = false;
    }

    /// 本块的大页提示是否生效。
    pub fn hugepage(&self) -> bool {
        self.hugepage
    }

    /// 字节数。
    pub fn len(&self) -> usize {
        self.bytes.len()
    }

    /// 是否空块。
    pub fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }

    /// 只读字节面。
    pub fn as_slice(&self) -> &[u8] {
        &self.bytes
    }

    /// 可写字节面(搬运的落地口)。
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        &mut self.bytes
    }

    /// **取出内部字节**(零拷贝;磁盘溢写把内容交给 I/O 任务时用 ——
    /// 159 MiB 的快照不该为了搬运再拷一份)。
    ///
    /// 取出即离开宿主账：`Drop` 会释放共享预算；内容本身交给调用方。
    pub fn into_bytes(mut self) -> Vec<u8> {
        // 先把预算按**原始长度**释放，再把 Vec 移出；否则 Drop 看到的 len=0
        // 会漏账（共享池会被永久占住）。
        self.release_budget();
        std::mem::take(&mut self.bytes)
    }
}

impl Drop for HostBlock {
    fn drop(&mut self) {
        self.release_budget();
    }
}

/// 宿主层(有界 + 可驱逐 + 缓冲复用)。`free_cap` = 空转缓冲保留上限。
///
/// **键泛型**(S2):KV 块账房按 `ChainHash`(内容身份)驻留,状态快照域按 [`SnapKey`]
/// (块边界身份)—— 两个账域各自一本账,键类型把"混用"挡在类型上。
#[derive(Debug)]
pub struct HostTier<K = ChainHash> {
    block_bytes: usize,
    /// 本层上限；共享档 = 两个账域总预算（真实占用由 `shared` 记）。
    budget_bytes: usize,
    /// **跨账域共享预算**（`None` = 本层独占的旧式预算）。
    shared: Option<SharedTierBudgetRef>,
    free_cap: usize,
    resident: BTreeMap<K, HostBlock>,
    free: Vec<HostBlock>,
    /// 因容量驱逐而累计释放的字节(报告面)。
    evicted_bytes: u64,
    /// **同身份重复落地**次数(账漂指纹;2026-10-24 粘性毒化案新增)。
    ///
    /// 判据：`K` 是内容寻址链哈希 ⇒ 同身份 = 同内容，落地幂等可合并；
    /// 但这个计数非零意味着**上游两个账域账对不上**(典型成因：重绑设备时
    /// 没丢旧宿主副本)，必须当告警看，不是当正常路径看。
    duplicate_landings: u64,
    /// 大页提示未生效的块数(可观测面;0 = 全部生效)。
    /// 它不等于错误:提示只影响"冷写缺页速度"(159 MiB: 12ms vs 80ms),不影响内容。
    hint_failures: usize,
    /// **已借出、尚未落账**的块数(swap 在飞批次)。
    ///
    /// 为什么必须记（2026-10-28 W2 定谳）：下沉是**分离式**的（`plan` 借台 →
    /// 命令在飞 → `commit` 晚一拍落账）。借出的缓冲既不在 `resident` 也不在
    /// `free` ⇒ 旧账**看不见它们**，于是 `acquire` 放行、`land` 才发现已越界
    /// （实测 255k 会话第 2 轮追加：「宿主层越界 …（需先驱逐）」= 整发 500，
    /// 过账 16 MiB = 在飞批次的块数）。本字段让预算看到**物理占用**。
    outstanding: usize,
}

/// 宿主层键(可寻址 + 可打印)。
pub trait HostKey: Ord + Copy + std::fmt::Debug {}
impl HostKey for ChainHash {}
impl HostKey for crate::utils::id::SnapKey {}

/// 空转缓冲默认保留上限(块数)。
const DEFAULT_FREE_CAP: usize = 4;

impl<K: HostKey> HostTier<K> {
    /// 构造。`budget_bytes = 0` = **关层**(任何落位都拒)。
    pub fn new(block_bytes: usize, budget_bytes: usize) -> StoreResult<Self> {
        if block_bytes == 0 {
            return Err(StoreError::Invariant("宿主层块字节为 0".into()));
        }
        if budget_bytes != 0 && budget_bytes < block_bytes {
            return Err(StoreError::Budget(format!(
                "宿主层预算 {budget_bytes} 装不下单块 {block_bytes}(按块粒度对齐)"
            )));
        }
        Ok(Self {
            block_bytes,
            budget_bytes,
            shared: None,
            free_cap: DEFAULT_FREE_CAP,
            resident: BTreeMap::new(),
            free: Vec::new(),
            evicted_bytes: 0,
            duplicate_landings: 0,
            hint_failures: 0,
            outstanding: 0,
        })
    }

    /// **共享档构造**：`budget_bytes` = 两个账域总预算；本层不再单独切分。
    pub(crate) fn new_shared(block_bytes: usize, shared: SharedTierBudgetRef) -> StoreResult<Self> {
        if block_bytes == 0 {
            return Err(StoreError::Invariant("宿主层块字节为 0".into()));
        }
        let budget_bytes = shared
            .lock()
            .map_err(|_| StoreError::Invariant("共享层预算锁中毒".into()))?
            .total_bytes();
        // 共享档允许“本账域单块 > 总池”（该账域永远借不到，但另一个账域仍可用）；
        // 不在这里拒 —— 否则小快照池会被 KV 的大块粒度误杀。
        Ok(Self {
            block_bytes,
            budget_bytes,
            shared: Some(shared),
            free_cap: DEFAULT_FREE_CAP,
            resident: BTreeMap::new(),
            free: Vec::new(),
            evicted_bytes: 0,
            duplicate_landings: 0,
            hint_failures: 0,
            outstanding: 0,
        })
    }

    /// 共享预算句柄（`None` = 本地预算）。
    pub(crate) fn shared_budget(&self) -> Option<&SharedTierBudgetRef> {
        self.shared.as_ref()
    }

    /// 本层已计入共享预算的物理字节（驻留 + 空转 + 在飞借台）。
    pub(crate) fn physical_bytes(&self) -> usize {
        self.used_bytes() + self.free_bytes() + self.outstanding * self.block_bytes
    }

    /// 单块字节。
    pub fn block_bytes(&self) -> usize {
        self.block_bytes
    }

    /// 本层上限(0 = 关层)。
    pub fn budget_bytes(&self) -> usize {
        self.budget_bytes
    }

    /// 是否关层。
    pub(crate) fn is_disabled(&self) -> bool {
        self.budget_bytes == 0
    }

    /// 取一块空缓冲(优先复用;新建时**先判预算** —— 超界响亮拒)。
    pub fn acquire(&mut self) -> StoreResult<HostBlock> {
        if let Some(mut b) = self.free.pop() {
            // 空转缓冲 → 借出台(free → outstanding)。
            // 若该缓冲来自 `take`（预算已释放），重新入账后才可借出。
            if !b.is_accounted() {
                if let Some(shared) = self.shared.clone() {
                    if let Err(e) = b.attach_budget(shared) {
                        self.free.push(b);
                        return Err(e);
                    }
                }
            }
            self.outstanding += 1;
            return Ok(b);
        }
        self.alloc_new()
    }

    /// **新分配一块**（不碰空转表）。
    ///
    /// 与 `acquire` 的空转分支分离：需要“新增”缓冲时走这里（空转表里的块
    /// 不能被同一个调用者再借出去）。预算检查与 `acquire` 同源。
    fn alloc_new(&mut self) -> StoreResult<HostBlock> {
        if self.is_disabled() {
            return Err(StoreError::Exhausted("宿主层已关闭(host_bytes = 0)".into()));
        }
        // **物理占用** = 驻留 + 空转 + 在飞借台 + 本次;在飞那块旧账看不见。
        let after = self.used_bytes()
            + self.free_bytes()
            + self.outstanding * self.block_bytes
            + self.block_bytes;
        if let Some(shared) = self.shared.clone() {
            let ok = shared
                .lock()
                .map_err(|_| StoreError::Invariant("共享层预算锁中毒".into()))?
                .try_reserve(self.block_bytes);
            if !ok {
                return Err(StoreError::Exhausted(format!(
                    "共享宿主层越界:需 {}B(驻留 {} + 空转 {} + 在飞 {} 块)",
                    self.block_bytes,
                    self.used_bytes(),
                    self.free_bytes(),
                    self.outstanding
                )));
            }
            let mut b = HostBlock::zeroed(self.block_bytes);
            b.bind_reserved_budget(shared)?;
            if !b.hugepage() {
                self.hint_failures += 1;
            }
            self.outstanding += 1;
            return Ok(b);
        }
        if after > self.budget_bytes {
            return Err(StoreError::Exhausted(format!(
                "宿主层越界:{after} > {}(关层请置 0,放量请调大 host_bytes;在飞借台 {} 块)",
                self.budget_bytes, self.outstanding
            )));
        }
        let b = HostBlock::zeroed(self.block_bytes);
        if !b.hugepage() {
            self.hint_failures += 1;
        }
        self.outstanding += 1;
        Ok(b)
    }

    /// 宿主层剩余可借槽（共享档 = 共享余量 + 本层空转缓冲）。
    ///
    /// 共享预算锁中毒 ⇒ `Invariant` 上抛（F7）：不再回退到本地口径——那会看不见
    /// 别账域的占用，等于静默超卖。
    pub fn free_slots(&self) -> StoreResult<usize> {
        if self.is_disabled() {
            return Ok(0);
        }
        let shared_free = match self.shared.as_ref() {
            Some(b) => b
                .lock()
                .map_err(|_| StoreError::Invariant("共享层预算锁中毒".into()))?
                .available_bytes(),
            None => self.budget_bytes.saturating_sub(self.physical_bytes()),
        };
        Ok(self.free.len() + shared_free / self.block_bytes.max(1))
    }

    /// 大页提示未生效的块数(0 = 全部生效;>0 = 冷写回到 4 KiB 缺页速度 ——
    /// 159 MiB 约 80ms vs 12ms)。上报方:引擎在快照下沉点打点。
    pub(crate) fn hint_failures(&self) -> usize {
        self.hint_failures
    }

    /// **借一批空槽**(swap 命令的台子;§15)。
    ///
    /// 预算检查逐块走 [`Self::acquire`] ⇒ 中途越界 = 已借出的缓冲回小块池
    /// (**不留半台**),错误上抛。
    pub(crate) fn lend_slots(&mut self, n: usize) -> StoreResult<Vec<HostBlock>> {
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            match self.acquire() {
                Ok(b) => out.push(b),
                Err(e) => {
                    self.recycle_many(out);
                    return Err(e);
                }
            }
        }
        Ok(out)
    }

    /// **批量落账**(命令回执后:内容已写好,装回驻留表)。**两趟、零半途态**。
    ///
    /// 为什么要两趟(2026-10-24 粘性毒化案)：旧版逐项 `put` 边落边校验，
    /// 中途一撞重复/预算 ⇒ 前几块已落宿主、后面的没落，而调用方
    /// (`commit_offload`)的 `unbind` 整个不执行 ⇒ 形成“设备还绑着 + 宿主已有几块”
    /// 的**半半账**，下一次下沉同一块必再撞 ⇒ 每个后续 turn 全灭(须重启才解)。
    ///
    /// 现口径：
    /// ① 预检(**零副作用**)：尺寸不符 / 预算越界 ⇒ **一块都不落**直接 `Err`；
    /// ② 落地：同身份重复 = **同一内容**(K 内容寻址)⇒ 幂等换新，留本次刚从
    ///    设备搬来的那份(它对应设备现状)，旧缓冲回收，并计入
    ///    [`HostTier::duplicate_landings`](响亮，不静默)。
    pub fn land(&mut self, mut items: Vec<(K, HostBlock)>) -> StoreResult<()> {
        // ① 预检
        let mut fresh = 0usize;
        for (chain, buf) in &items {
            if buf.len() != self.block_bytes {
                return Err(StoreError::Invariant(format!(
                    "宿主块大小不符:{} ≠ {}",
                    buf.len(),
                    self.block_bytes
                )));
            }
            if !self.resident.contains_key(chain) {
                fresh += 1;
            }
        }
        // 共享档：借台/外部装入的块必须先入共享账（已入账的块不重复 reserve）。
        self.bind_items_budget(&mut items)?;
        // 落地后物理占用 = 驻留(+新落) + 仍在飞的借台(其余批次)
        let landing = items.len().min(self.outstanding);
        let remain = self.outstanding - landing;
        if self.shared.is_none() {
            let after = self.used_bytes() + fresh * self.block_bytes + remain * self.block_bytes;
            if self.budget_bytes != 0 && after > self.budget_bytes {
                return Err(StoreError::Exhausted(format!(
                    "宿主层越界:{after} > {}(需先驱逐;在飞借台 {} 块)",
                    self.budget_bytes, remain
                )));
            }
        }
        self.outstanding = remain;
        // ② 落地
        for (chain, buf) in items {
            if let Some(stale) = self.resident.remove(&chain) {
                self.recycle(stale);
                self.duplicate_landings += 1;
            }
            self.resident.insert(chain, buf);
        }
        Ok(())
    }

    /// 把未入账的块挂到共享预算上；**先整批 reserve，再挂句柄**（零半态）。
    fn bind_items_budget(&mut self, items: &mut [(K, HostBlock)]) -> StoreResult<()> {
        let Some(shared) = self.shared.clone() else {
            return Ok(());
        };
        let need = items
            .iter()
            .filter(|(_, b)| !b.is_accounted())
            .count()
            .saturating_mul(self.block_bytes);
        if need > 0 {
            let mut ok = shared
                .lock()
                .map_err(|_| StoreError::Invariant("共享层预算锁中毒".into()))?
                .try_reserve(need);
            if !ok {
                // 空转缓冲仍占共享账；落地前先真释放，再重试一次。
                self.free.clear();
                ok = shared
                    .lock()
                    .map_err(|_| StoreError::Invariant("共享层预算锁中毒".into()))?
                    .try_reserve(need);
            }
            if !ok {
                return Err(StoreError::Exhausted(format!(
                    "共享宿主层越界:落地需再预留 {need}B"
                )));
            }
        }
        for (_, b) in items.iter_mut() {
            if !b.is_accounted() {
                b.bind_reserved_budget(shared.clone())?;
            }
        }
        Ok(())
    }

    /// 同身份重复落地次数(账漂指纹;报告面用)。
    pub(crate) fn duplicate_landings(&self) -> u64 {
        self.duplicate_landings
    }

    /// 取消一批已借出但不会回执的槽台（失败 connector 的缓冲已 drop）；
    /// 只回收 outstanding 计数，防止预算虚占。
    pub(crate) fn cancel_staging(&mut self, n: usize) {
        self.outstanding = self.outstanding.saturating_sub(n);
    }

    /// **批量回收空转缓冲**(换入后内容已上行;超 `free_cap` 的真释放)。
    pub(crate) fn recycle_many(&mut self, bufs: Vec<HostBlock>) {
        // 这些都是**借出台还回来**的缓冲(超界回滚 / 回灌失败回滚)
        self.outstanding = self.outstanding.saturating_sub(bufs.len());
        for b in bufs {
            self.recycle(b);
        }
    }

    /// **落地缺口**（零副作用预判;块数 = 必须先腾出的宿主槽）。
    ///
    /// 用途:执行面在 `land` 之前问一次 ⇒ 缺口 > 0 就先按政策**驱逐**再落
    /// （`commit_offload` 的活性兜底;2026-10-28 255k 会话第 2 轮实测
    /// 「宿主层越界 …（需先驱逐）」= 整发 500）。
    ///
    /// 算式与 [`Self::land`] **逐字同源**（含在飞借台）—— 两处各算一份就是
    /// 下一次"预判说没事、落地却拒"的同类事故。
    pub(crate) fn land_deficit(&self, fresh: usize, landing: usize) -> usize {
        if self.budget_bytes == 0 {
            return 0;
        }
        // 共享档：借台/落地块已经计入共享账；没有“落地才新增”的缺口。
        if self.shared.is_some() {
            return 0;
        }
        let remain = self.outstanding.saturating_sub(landing);
        let after = self.used_bytes() + (fresh + remain) * self.block_bytes;
        after
            .saturating_sub(self.budget_bytes)
            .div_ceil(self.block_bytes.max(1))
    }

    /// 登记驻留(内容落到宿主层)。
    pub fn put(&mut self, block: K, mut buf: HostBlock) -> StoreResult<()> {
        if buf.len() != self.block_bytes {
            return Err(StoreError::Invariant(format!(
                "宿主块大小不符:{} ≠ {}",
                buf.len(),
                self.block_bytes
            )));
        }
        if self.resident.contains_key(&block) {
            return Err(StoreError::Invariant(format!("块 {block:?} 已在宿主层")));
        }
        if let Some(shared) = self.shared.clone() {
            if !buf.is_accounted() {
                if let Err(e) = buf.attach_budget(shared.clone()) {
                    // 空转缓冲仍占共享账：先释放，再重试；仍失败则上抛原错误。
                    self.free.clear();
                    buf.attach_budget(shared).map_err(|_| e)?;
                }
            }
        } else {
            let remain = self.outstanding.saturating_sub(1);
            let after = self.used_bytes() + remain * self.block_bytes + self.block_bytes;
            if self.budget_bytes != 0 && after > self.budget_bytes {
                return Err(StoreError::Exhausted(format!(
                    "宿主层越界:{after} > {}(需先驱逐;在飞借台 {} 块)",
                    self.budget_bytes, remain
                )));
            }
        }
        // 本块来自借台 ⇒ 结算在飞计数
        self.outstanding = self.outstanding.saturating_sub(1);
        self.resident.insert(block, buf);
        Ok(())
    }

    /// 取走驻留内容(回灌设备时用;缓冲所有权移出,由调用方决定复用或释放)。
    pub fn take(&mut self, block: K) -> StoreResult<HostBlock> {
        self.resident
            .remove(&block)
            .ok_or_else(|| StoreError::Unknown(format!("块 {block:?} 不在宿主层")))
    }

    /// 只读查看。
    pub fn get(&self, block: K) -> Option<&HostBlock> {
        self.resident.get(&block)
    }

    /// 该键当前是否有宿主副本。
    pub fn contains(&self, block: K) -> bool {
        self.get(block).is_some()
    }

    /// 驱逐(内容丢弃;缓冲回小块池,超上限则真释放)。
    pub fn evict(&mut self, block: K) -> StoreResult<usize> {
        let buf = self
            .resident
            .remove(&block)
            .ok_or_else(|| StoreError::Unknown(format!("块 {block:?} 不在宿主层")))?;
        let bytes = buf.len();
        self.evicted_bytes += bytes as u64;
        self.recycle(buf);
        Ok(bytes)
    }

    /// **键重挂**(前缀无感删除的宿主半;2026-10-23):驻留内容换一个身份。
    ///
    /// 只动账 —— 内容零搬运(删除是"搬运记忆":状态内容对平移后的位置帧依然
    /// 成立,变的只是它的**身份** = 块边界哈希)。两条响亮拒与
    /// [`crate::gdn::StateStore::rekey_snap`] 同律:`old` 不在账 / `new` 已在账
    /// (覆盖会让两处身份指向同一份内容,账与槽位映射随即分叉)。
    pub fn rekey(&mut self, old: K, new: K) -> StoreResult<()> {
        if self.resident.contains_key(&new) {
            return Err(StoreError::Invariant(format!(
                "宿主层重挂:{new:?} 已在账(不许覆盖)"
            )));
        }
        let buf = self
            .resident
            .remove(&old)
            .ok_or_else(|| StoreError::Unknown(format!("宿主层重挂:{old:?} 不在账")))?;
        self.resident.insert(new, buf);
        Ok(())
    }

    /// 驻留块号(驱逐序输入;调用方按策略排序)。
    pub(crate) fn resident_blocks(&self) -> Vec<K> {
        self.resident.keys().copied().collect()
    }

    /// 驻留内容字节。
    pub fn used_bytes(&self) -> usize {
        self.resident.len() * self.block_bytes
    }

    /// 空转缓冲字节(真实占用的 RAM,报告面要算上)。
    pub fn free_bytes(&self) -> usize {
        self.free.len() * self.block_bytes
    }

    /// 驱逐累计字节。
    pub fn evicted_bytes(&self) -> u64 {
        self.evicted_bytes
    }

    /// **释放空转缓冲**（跨账域让位/关层时用；drop 会把共享预算真正还给总账）。
    pub(crate) fn drop_free(&mut self) {
        self.free.clear();
    }

    fn recycle(&mut self, buf: HostBlock) {
        // 共享档：未入账的块（来自 `take`，预算已释放）不再留空转表 ——
        // 留着会让 `free_slots` 虚高，且它已经不占共享账。
        if self.shared.is_some() && !buf.is_accounted() {
            return; // drop ⇒ 真释放
        }
        if self.free.len() < self.free_cap {
            self.free.push(buf);
        }
        // 超出上限:drop ⇒ 真释放
    }
}

// ─────────────────── 搬运期槽台(§15 swap 的 Connector) ───────────────────

/// **搬运期的槽台**(设计卷 §15):一块逻辑块 = 一个槽(连续 `slot_bytes`)。
///
/// 生命周期:store 建台(借空缓冲)→ 随 `swap` 命令**移入** server(server 按
/// 槽号 + 槽内偏移逐片读写)→ 回执**原箱奉还** → store 拆台(`HostTier::land`
/// 落账,或 `recycle_many` 回收)。
///
/// **单主零锁**:命令期间台子的所有权在 server(无共享、无 `Mutex`);
/// **层级知识不外泄** —— server 只看见 [`Connector`] 三件(put/get/tier_name)。
///
/// 为什么台子不借自 `HostTier` 本身:宿主层是常驻账(驻留表 + 预算 + LRU),
/// 而台子是**一次命令的视图** —— 两者生命周期不同,拆开才便于「命令进行中
/// 宿主账不动」这条审计。
pub struct SlotTable {
    slots: Vec<HostBlock>,
}

impl SlotTable {
    /// **回执取回槽台**（单主语义：命令把 connector 原箱奉还；类型不符 = 响亮拒）。
    pub fn reclaim(
        conn: Box<dyn owl_iface::contract::Connector + Send>,
    ) -> crate::StoreResult<SlotTable> {
        conn.unbox()
            .downcast::<SlotTable>()
            .map(|b| *b)
            .map_err(|_| {
                crate::StoreError::Invariant(
                    "swap 回执的连接器不是 SlotTable(实现面自洽性违约)".into(),
                )
            })
    }

    /// 建台(槽号 = 入参顺序)。
    pub fn new(slots: Vec<HostBlock>) -> Self {
        Self { slots }
    }

    /// 单槽台(单块搬运)。
    pub fn one(buf: HostBlock) -> Self {
        Self { slots: vec![buf] }
    }

    /// 槽数。
    pub fn len(&self) -> usize {
        self.slots.len()
    }

    /// 是否空台。
    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    /// 拆台取回缓冲(顺序 = 槽号序)。
    pub fn into_slots(self) -> Vec<HostBlock> {
        self.slots
    }

    /// 槽号 → 缓冲(诊断/测试面)。
    pub fn slot(&self, slot: ConnSlot) -> Option<&HostBlock> {
        self.slots.get(slot.0 as usize)
    }

    /// 片窗口(统一越界/溢出检查 —— put/get 同一条口径)。
    fn window(
        &self,
        slot: ConnSlot,
        off: usize,
        len: usize,
    ) -> Result<std::ops::Range<usize>, ModelError> {
        let i = slot.0 as usize;
        let n = self.slots.len();
        let buf = self
            .slots
            .get(i)
            .ok_or_else(|| ModelError::Msg(format!("槽台越界:槽 {i} ≥ 台面 {n} 槽")))?;
        let end = off
            .checked_add(len)
            .ok_or_else(|| ModelError::Msg(format!("槽 {i} 偏移溢出:{off}+{len}")))?;
        if end > buf.len() {
            return Err(ModelError::Msg(format!(
                "槽 {i} 越界:{off}+{len} > 槽字节 {}",
                buf.len()
            )));
        }
        Ok(off..end)
    }
}

impl Connector for SlotTable {
    fn put(&mut self, slot: ConnSlot, off: usize, bytes: &[u8]) -> Result<(), ModelError> {
        let r = self.window(slot, off, bytes.len())?;
        let i = slot.0 as usize;
        let buf = self.slots.get_mut(i).expect("window 刚验过");
        buf.as_mut_slice()[r].copy_from_slice(bytes);
        Ok(())
    }

    fn get(&self, slot: ConnSlot, off: usize, out: &mut [u8]) -> Result<(), ModelError> {
        let r = self.window(slot, off, out.len())?;
        let buf = self.slots.get(slot.0 as usize).expect("window 刚验过");
        out.copy_from_slice(&buf.as_slice()[r]);
        Ok(())
    }

    fn tier_name(&self) -> &'static str {
        "ram"
    }

    fn unbox(self: Box<Self>) -> Box<dyn std::any::Any + Send> {
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `land` 预检失败 ⇒ **零副作用**(旧版逐项 `put` 边落边校验,会在
    /// 撞错前把前几块落进去 ⇒ “设备还绑 + 宿主已有几块”的半半账;
    /// 2026-10-24 粘性毒化案的放大器)。
    /// F7 回归：共享预算锁中毒必须 `Invariant` 上抛，不许回退本地口径。
    #[test]
    fn shared_budget_poison_is_loud() {
        use crate::tier::shared_budget::SharedTierBudget;
        let shared = SharedTierBudget::new(4096);
        let t: HostTier<ChainHash> = HostTier::new_shared(1024, shared.clone()).expect("共享档");
        // 持锁 panic ⇒ 其他句柄看到中毒。
        let poison = shared.clone();
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _g = poison.lock().expect("首次加锁");
            panic!("故意中毒");
        }));
        assert!(shared.is_poisoned(), "前置：锁应已中毒");
        let err = t.free_slots().expect_err("中毒必须报错，不许返回本地口径");
        assert!(matches!(err, StoreError::Invariant(_)), "得 {err:?}");
    }

    #[test]
    fn land_rejects_without_half_landed_state() {
        let mut t: HostTier = HostTier::new(1024, 2048).expect("构造");
        let items = vec![
            (ChainHash::new(1), HostBlock::from_bytes(vec![7u8; 1024])),
            (ChainHash::new(2), HostBlock::from_bytes(vec![7u8; 512])), // 尺寸不符
        ];
        let err = t.land(items).expect_err("尺寸不符必须响亮拒");
        assert!(matches!(err, StoreError::Invariant(_)), "得 {err:?}");
        assert_eq!(t.used_bytes(), 0, "预检失败 ⇒ 一块都不落");
        assert!(t.resident_blocks().is_empty(), "驻留表不得动");
    }

    /// 超预算同样零副作用(预算在预检统一校,不靠逐块撞墙)。
    #[test]
    fn land_over_budget_lands_nothing() {
        let mut t: HostTier = HostTier::new(1024, 2048).expect("构造");
        let items = vec![
            (ChainHash::new(1), HostBlock::from_bytes(vec![1u8; 1024])),
            (ChainHash::new(2), HostBlock::from_bytes(vec![2u8; 1024])),
            (ChainHash::new(3), HostBlock::from_bytes(vec![3u8; 1024])),
        ];
        assert!(matches!(
            t.land(items).expect_err("3 块超 2 块预算"),
            StoreError::Exhausted(_)
        ));
        assert_eq!(t.used_bytes(), 0, "超预算 ⇒ 零副作用");
    }

    /// 同身份重复落地 = 同内容(K 是内容寻址链哈希)⇒ **幂等换新**,
    /// 但必须**留下指纹**(`duplicate_landings`)供报面追问,不静默吞过。
    #[test]
    fn land_merges_duplicate_identity_loudly() {
        let mut t: HostTier = HostTier::new(1024, 2048).expect("构造");
        let k = ChainHash::new(1);
        t.put(k, HostBlock::from_bytes(vec![1u8; 1024]))
            .expect("先落");
        t.land(vec![(k, HostBlock::from_bytes(vec![2u8; 1024]))])
            .expect("同身份 ⇒ 不该炸 turn");
        assert_eq!(t.used_bytes(), 1024, "不重复占预算(驻留只一份)");
        assert_eq!(t.resident_blocks().len(), 1, "驻留表不涨");
        assert_eq!(
            t.free_bytes(),
            1024,
            "旧副本进空转缓冲(RAM 复用,不白还又要)"
        );
        assert_eq!(
            t.get(k).map(|b| b.as_slice()[0]),
            Some(2),
            "留本次从设备搬来的那份"
        );
        assert_eq!(t.duplicate_landings(), 1, "账漂指纹必须记账");
    }

    #[test]
    fn disabled_tier_rejects_loudly() {
        let mut t: HostTier = HostTier::new(1024, 0).expect("构造");
        assert!(t.is_disabled());
        let err = t.acquire().expect_err("关层必须拒");
        assert!(matches!(err, StoreError::Exhausted(_)), "得 {err:?}");
    }

    /// **大页提示的记账律**(2026-10-19;§9.1(6)b):
    /// ① 块自述提示结果(`HostBlock::hugepage`);
    /// ② `HostTier::hint_failures` = 借出块里提示未生效的**块数**(可观测面,不许静默);
    /// ③ 环境无关:本机 THP 姿态若不开,断言仍然成立(只声明二者一致)。
    #[test]
    fn hugepage_hint_is_counted() {
        let mut t: HostTier = HostTier::new(1024, 4096).expect("构造");
        let mut ok = 0usize;
        let mut fail = 0usize;
        for _ in 0..3 {
            let b = t.acquire().expect("借块");
            if b.hugepage() {
                ok += 1;
            } else {
                fail += 1;
            }
        }
        assert_eq!(ok + fail, 3);
        assert_eq!(
            t.hint_failures(),
            fail,
            "上报计数须与块自述一致(ok={ok} fail={fail})"
        );
        // 大块 ≥ 2MiB 在 Linux+THP[madvise] 上应拿到提示(拿不到也不断言,只打印事实)
        let big = HostBlock::zeroed(4 << 20);
        eprintln!("[host] 4MiB 块大页提示生效 = {}(本机 THP 姿态见 /sys/kernel/mm/transparent_hugepage/enabled)", big.hugepage());
        assert_eq!(big.len(), 4 << 20);
    }

    /// 槽台:越界/溢出必须**响亮拒**(不静默截断);多槽按号各就各位。
    #[test]
    fn slot_table_is_bounds_checked_and_addressed_by_slot() {
        let mut t = SlotTable::new(vec![HostBlock::zeroed(16), HostBlock::zeroed(16)]);
        t.put(ConnSlot(1), 4, &[7u8; 8]).expect("写槽 1");
        let mut out = [0u8; 8];
        t.get(ConnSlot(1), 4, &mut out).expect("读槽 1");
        assert_eq!(out, [7u8; 8]);
        let mut zero = [9u8; 8];
        t.get(ConnSlot(0), 4, &mut zero).expect("读槽 0");
        assert_eq!(zero, [0u8; 8], "槽 0 未被写");
        assert!(
            matches!(t.put(ConnSlot(2), 0, &[0u8; 4]), Err(ModelError::Msg(_))),
            "槽号越界"
        );
        assert!(
            matches!(t.put(ConnSlot(0), 12, &[0u8; 8]), Err(ModelError::Msg(_))),
            "槽内越界"
        );
        assert!(
            matches!(
                t.get(ConnSlot(0), usize::MAX, &mut [0u8; 4]),
                Err(ModelError::Msg(_))
            ),
            "偏移溢出"
        );
        assert_eq!(t.tier_name(), "ram");
    }

    #[test]
    fn budget_is_enforced_and_content_can_be_evicted() {
        let mut t: HostTier = HostTier::new(1024, 2048).expect("构造");
        let a = t.acquire().expect("块 A");
        let b = t.acquire().expect("块 B");
        t.put(ChainHash::new(1), a).expect("驻留 A");
        t.put(ChainHash::new(2), b).expect("驻留 B");
        assert_eq!(t.used_bytes(), 2048);
        // 第三块:预算满 ⇒ 响亮拒(必须先驱逐)
        assert!(matches!(t.acquire(), Err(StoreError::Exhausted(_))));
        // 驱逐一块 ⇒ 有位置了
        let freed = t.evict(ChainHash::new(1)).expect("驱逐");
        assert_eq!(freed, 1024);
        assert_eq!(t.used_bytes(), 1024);
        assert_eq!(t.free_bytes(), 1024, "缓冲进小块池(可复用)");
        assert_eq!(t.evicted_bytes(), 1024);
        let c = t.acquire().expect("复用小块池");
        t.put(ChainHash::new(3), c).expect("驻留 C");
        assert_eq!(
            t.resident_blocks(),
            vec![ChainHash::new(2), ChainHash::new(3)]
        );
    }

    #[test]
    fn free_list_is_capped_so_ram_is_really_returned() {
        let mut t: HostTier = HostTier::new(512, 64 * 1024).expect("构造");
        for i in 0..32u64 {
            let b = t.acquire().expect("块");
            t.put(ChainHash::new(i), b).expect("驻留");
        }
        for i in 0..32u64 {
            t.evict(ChainHash::new(i)).expect("驱逐");
        }
        assert!(t.free_bytes() <= DEFAULT_FREE_CAP * 512, "小块池必须有上限");
        assert_eq!(t.used_bytes(), 0);
    }

    /// **键重挂**(前缀无感删除):内容零搬运;两条响亮拒各一例。
    #[test]
    fn rekey_moves_content_without_copy() {
        let mut t: HostTier = HostTier::new(256, 4096).expect("构造");
        let b = t.acquire().expect("块");
        t.put(ChainHash::new(1), b).expect("驻留");
        assert!(
            matches!(
                t.rekey(ChainHash::new(9), ChainHash::new(2)),
                Err(StoreError::Unknown(_))
            ),
            "不在账 ⇒ 拒(不许猜)"
        );
        let b2 = t.acquire().expect("块");
        t.put(ChainHash::new(2), b2).expect("驻留");
        assert!(
            matches!(
                t.rekey(ChainHash::new(1), ChainHash::new(2)),
                Err(StoreError::Invariant(_))
            ),
            "目标已在账 ⇒ 拒(不许覆盖)"
        );
        t.rekey(ChainHash::new(1), ChainHash::new(3)).expect("重挂");
        assert_eq!(
            t.resident_blocks(),
            vec![ChainHash::new(2), ChainHash::new(3)],
            "旧键消失、新键在场"
        );
        assert_eq!(t.used_bytes(), 512, "字节随账走(没有复制)");
    }

    #[test]
    fn double_put_and_unknown_take_are_loud() {
        let mut t: HostTier = HostTier::new(256, 4096).expect("构造");
        let b = t.acquire().expect("块");
        t.put(ChainHash::new(9), b).expect("驻留");
        let b2 = t.acquire().expect("块");
        assert!(matches!(
            t.put(ChainHash::new(9), b2),
            Err(StoreError::Invariant(_))
        ));
        assert!(matches!(
            t.take(ChainHash::new(77)),
            Err(StoreError::Unknown(_))
        ));
    }
}


/// **宿主让位计划**（纯查询；engine 只执行 KV 丢弃/快照逐出后回报 commit）。
///
/// `kv_chains` = 先丢的宿主 KV 块（按 store 冷序）；仍缺槽时 `snap_keys`
/// = 要逐出/降层的宿主快照（按 store 快照出序）。两者都由 store 算。
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct HostReliefPlan {
    /// 先丢的宿主 KV 块身份（一个身份占一个宿主块）。
    pub kv_chains: Vec<ChainHash>,
    /// 再逐出的宿主快照键（盘上有副本则只降层，不丢内容）。
    pub snap_keys: Vec<SnapKey>,
}

impl HostReliefPlan {
    /// 是否无票（无需让位）。
    pub fn is_empty(&self) -> bool {
        self.kv_chains.is_empty() && self.snap_keys.is_empty()
    }
}

/// **宿主满时的统一溢写计划**（`StoreCore::plan_host_spill`）。
#[derive(Clone, Debug, Default)]
pub struct HostSpillPlan {
    /// 先落盘的快照（最冷先走；每条释放多个宿主槽）。
    pub snaps: Vec<crate::SnapKey>,
    /// 再落盘的 KV 块（宿主副本确实在场；溢写不丢内容）。
    pub chains: Vec<crate::ChainHash>,
}
