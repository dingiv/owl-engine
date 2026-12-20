//! KV 块账房(`KvBlockStore`)—— **一条链**的"账 + 宿主物理 + 搬运口"(设计卷 §10)。
//!
//! # 分工(裁决⑪)
//!
//! ```text
//! engine  决定"什么时候换、换哪条链、谁不能动"     ← 调用方
//! KvBlockStore 实现"换什么、搬到哪层、账怎么走"        ← 本文件
//! server  执行"地址计算 / DMA / 一次 ack"          ← 只认 Bytes 与字节长度
//! ```
//!
//! # 为什么需要独立的块账房，而不是裸 `KvStore`
//!
//! engine 侧只该认一个类型(接口唯一);`KvStore` 收成 store 的内部件 ⇒ 本类型对外
//! 提供:①控制面(命中/增长/登记/归还;同步、零 I/O)②**布局注册**(id 级,`epoch`)③
//! 数据面(换出/换回)只出 `OutPlan` / `InPlan` / `ReadPlan`；真正的
//! `dtoh_at` / `upload_pinned_on` 在 **engine 的 `io::moves`** 执行。
//!
//! # 注册制(设计卷 §10.3 推论 A)
//!
//! 换出要把"逻辑块"落到**每层缓冲的一个页**上,所以账房必须知道"块 → 片段"的映射。
//! 该映射**由 engine 在 boot 注册一次**(id 级:`Bytes` 句柄 + 每页字节),此后所有交换
//! 只谈块身份;`epoch` 挡陈旧布局(池重建/几何变化 ⇒ 重注册)。
//!
//! # 现状(2026-10-16)
//!
//! - 控制面 / 布局 / 换出换回**已接线**;`host_bytes = 0`(默认)= **关宿主层**,
//!   此时换出会**响亮拒**(不静默降级)—— 行为与接线前完全一致。
//! - 片段读写是 **engine 的 I/O 执行面**（`dtoh_at` / `upload_pinned_on`）；
//!   本文件只出 `OutPlan` / `InPlan` / `ReadPlan` 与记账，不认 `DeviceClient`。
//!   批面（`DtohBatch`/`HtodBatch`）是下一步；它**不改本文件的 plan API**
//!   （engine 换执行实现即可）。

use owl_iface::contract::{Bytes, ConnSlot, SwapPiece};

pub(crate) mod chain;
mod ops;
pub(crate) mod slot;
pub(crate) mod store;
pub(crate) mod tree;

pub use chain::BlockTag;
pub(crate) use chain::ChainCursor;
pub(crate) use chain::hash_block;
pub use store::KvStore;
pub(crate) use store::{CacheUpdate, KvDiag, KvStats, TreeAccount};
pub(crate) use tree::PrefixMatch;

use crate::utils::error::{StoreError, StoreResult};
use crate::tier::host::{HostBlock, HostTier, SlotTable};
use crate::utils::id::ChainHash;
use crate::policy::EvictCandidate;

/// **块类**(策略维度;设计卷 §10.6)。
///
/// 每类将来各挂一套策略对象(KV = LRU;专家 = 热度;稠密核 = 永不驱逐)。
/// 现在只有 `KvPage` 在位,余下三类先把轴立起来(成本 = 一个枚举)。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockClass {
    /// attention KV 页(= 本引擎的逻辑块,32 token)。
    KvPage,
    /// GDN/线性注意力行(状态快照域,S2)。
    GdnRow,
    /// MoE 路由专家(可分层;热度驱动)。
    Expert,
    /// 稠密核权重(常驻,永不驱逐)。
    DenseCore,
}

/// **载体** —— store 里"东西在哪"的唯一表达(设计卷 §10.1)。
///
/// 身份(内容哈希)与载体**正交**:换层 = 换载体 + 台账挪一行,身份不变。
/// 裸指针只有 server 有,这里只有 id。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Carrier {
    /// 显存:槽号(server 持"槽 → 每层片段地址")。
    Device(u32),
    /// 宿主:宿主 slab(内容身份即键,故只记存在性)。
    Host,
    /// 磁盘(S6 落地;位先留 —— 出现即"未接线"响亮拒)。
    Disk,
}

/// 一块在设备上的**片段**(注册制;id 级 + 每页字节)。
#[derive(Clone, Debug)]
pub struct PieceSpec {
    /// 设备块句柄(**元数据,不是所有权** —— 生命周期归 engine 的池)。
    pub buf: Bytes,
    /// 每页字节(= 逻辑块在该缓冲内的步长)。
    pub stride_bytes: usize,
}

/// **池布局**(engine 在 boot 注册一次)。
#[derive(Clone, Debug)]
pub struct PoolLayout {
    /// 块类(策略分发键)。
    pub class: BlockClass,
    /// 布局代数(池重建/几何变化 ⇒ +1;旧代号的交换调用**响亮拒**)。
    pub epoch: u64,
    /// 每层 k/v 各一项(顺序无关,只要步长与句柄正确)。
    pub pieces: Vec<PieceSpec>,
}

impl PoolLayout {
    /// 一个逻辑块的总字节(Σ 片段步长)= 宿主缓冲的单块尺寸。
    pub fn slot_bytes(&self) -> usize {
        self.pieces.iter().map(|p| p.stride_bytes).sum()
    }
}

/// **链级卸载候选**(§14.6 链级卸载律):一整条可从链尾向链头搬完的链。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChainCand {
    /// 链尾身份(叶;沉这一条链的句柄)。
    pub tail: ChainHash,
    /// 链头身份(= 前缀起点;诊断/回灌面用)。
    pub head: ChainHash,
    /// 链上**设备驻留**的块数(本链可腾出的槽数)。
    pub dev_blocks: usize,
    /// 链总块数(含已在宿主的块)。
    pub blocks: usize,
    /// 链尾新鲜度(排序键;§14.6 律 4:链级新鲜度按**链尾**取)。
    pub last_use: u64,
}

/// **前缀缓存容量策略**(store 自决 —— 它是显存管理者;engine 只给事实与份额)。
///
/// 为什么放在 store:容量 = "多少块可以留在显存里等复用",这是**驻留决策**,
/// 与 `plan(need, protect) -> Verdict` 同一层。engine 只该给两件事实
/// (设备池页数 / 宿主预算)和一条**份额**政策,不该自己算 `nb/2`。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CachePolicy {
    /// 关缓存:树不匹配、不登记。
    Off,
    /// **显式条数上限**(测试/特殊档:绕开份额算式,语义精确)。
    #[allow(dead_code)]
    Cap(usize),
    /// **按份额**:设备池的 `permille‰` + **宿主槽全额**。
    ///
    /// 为什么加宿主槽:前缀索引**跨三层** —— 卸载到宿主的块仍占一个条目名额;
    /// 容量只按设备池算(旧 `nb/2`)会让"卸载后的条目立刻被容量逐出",
    /// 宿主层攒不住东西(实测:换出 2 块后条目即被逐 ⇒ 回灌永不触发)。
    Share {
        /// 设备池占比(千分比;1000 = 允许缓存与设备池等量)。
        permille: u16,
    },
}

/// 构造块账房配置(boot 一次)。
#[derive(Clone, Copy, Debug)]
pub struct KvBlockConfig {
    /// 池块容量(管理面页数)。
    pub slots: usize,
    /// 单块 token 数(本引擎 = 32;与 XQA `tokensPerPage` 对齐)。
    pub block_tokens: usize,
    /// 单块设备字节(**真源**,坑册 §42)。
    pub block_bytes: usize,
    /// 前缀缓存容量策略(见 [`CachePolicy`])。
    pub cache: CachePolicy,
    /// 宿主层预算(字节;**0 = 关层**,REQ C4 默认关)。
    pub host_bytes: usize,
    /// 块类。
    pub class: BlockClass,
    /// 链名(诊断:容量不足的文案里带上,池耗尽排障第一现场)。
    pub label: &'static str,
}

/// 账域的运行计数(报告面)。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KvBlockOps {
    /// 换出次数。
    pub offloads: u64,
    /// 换回次数。
    pub onloads: u64,
    /// 换出字节。
    pub offload_bytes: u64,
    /// 换回字节。
    pub onload_bytes: u64,
    /// **同步分配驱逐的块数**（Phase 2 后恒 0 的回归门）。
    ///
    /// 2026-10-25 起 `ensure_for_len` 只做纯分配；任何非零 = 有人把逐缓存
    /// 重新塞回了分配路径。链登记容量驱逐另记 [`Self::tree_evicted`]。
    pub ensure_evicted: u64,
    /// **链登记容量驱逐的块数**（`register_chain_offloaded` 启动按盘索引
    /// 重建树时的 `cache_cap` 驱逐；不是分配路径的同步驱逐）。
    pub tree_evicted: u64,
    /// 换出**命令**次数(块数见 `offloads`;§15 批面:一条 swap 搬 N 块)。
    pub offload_batches: u64,
    /// 换回**命令**次数(块数见 `onloads`)。
    pub onload_batches: u64,
    /// **宿主层让位**真删的块数(执行面兜底;>0 = 计划面曾乐观/滞后,
    /// 是"宿主满没人逐"的指纹)。
    pub host_relief_blocks: u64,
    /// **宿主副本缺失**的删除次数(幂等删除;>0 = 树账说宿主、宿主内容已不在)。
    /// 2026-10-25:回灌计划失败回滚会丢内容(已修);本计数是**账漂指纹**。
    pub host_drop_missing: u64,
}

/// 账房报告告(设计卷 §10 报告口径)。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvBlockStats {
    /// 块类。
    pub class: BlockClass,
    /// 布局代数(`None` = 未注册)。
    pub epoch: Option<u64>,
    /// 单块设备字节(对账口:字节 = 块数 × 本值)。
    pub block_bytes: usize,
    /// 单块 token 数(页)。
    pub block_tokens: usize,
    /// 槽总容量。
    pub slots_total: usize,
    /// 自由槽。
    pub slots_free: usize,
    /// 缓存条目数。
    pub cached_blocks: usize,
    /// 宿主承载条目数（`KvBlockStore` 原生；`StoreCore::kv_block_stats` 会扣除盘上-only）。
    pub host_blocks: usize,
    /// 盘上驻留条目数（`StoreCore::kv_block_stats` 从 DiskTier 合并）。
    pub disk_blocks: usize,
    /// 设备侧缓存字节(树绑定条目面)。
    pub gpu_bytes: usize,
    /// **池实占字节**(槽账真源:已用槽 × 块字节)。
    pub occupied_bytes: usize,
    /// **可直接搬动的设备面字节**(引用 = 1;§23.2 准入可动面真源)。
    pub movable_bytes: usize,
    /// 宿主侧驻留字节。
    pub host_bytes: usize,
    /// 宿主层预算(0 = 关层)。
    pub host_budget_bytes: usize,
    /// 运行计数。
    pub ops: KvBlockOps,
}

/// **KV 块账房**:一条链的账 + 宿主物理 + 搬运口。
pub struct KvBlockStore {
    kv: KvStore,
    host: HostTier,
    layout: Option<PoolLayout>,
    /// **peer 平面布局**(TP;`None` = 单卡)。设备块 id 是**每 rank 一套**
    /// (句柄 id 不能跨账本解析)⇒ 每个平面用自己的 `PieceSpec` 组片。
    layout_peer: Option<PoolLayout>,
    ops: KvBlockOps,
    class: BlockClass,
    label: &'static str,
    /// **宿主账域的平面数 = TP world**(2026-10-20 双卡 KVMem 立案)。
    ///
    /// 语义:一条链在宿主层占**一个槽**,槽内是 `planes × block_bytes` ——
    /// 每 rank 半页 KV 各占一个平面(`pieces_on_plane` 给平面偏移)。
    /// 单卡恒 1(行为与历史逐位相同)。
    planes: usize,
}

#[allow(dead_code)] // 低层/测试内部 API：公开面收窄后仅内部或诊断路径使用
impl KvBlockStore {
    /// 构造块账房(唯一入口;宿主层 `host_bytes = 0` ⇒ 关层)。
    ///
    /// `slots = 0` = **该账域未启用**(例:非投机档的 MTP 链)—— 合法;
    /// 误用(去要槽)= `Exhausted` 响亮拒,与接线前的 0 块页池同语义。
    pub fn open(cfg: KvBlockConfig) -> StoreResult<Self> {
        Self::open_planes(cfg, 1)
    }

    /// 构造块账房(**TP 档**:`planes` = world ⇒ 宿主槽 = world × 单页字节)。
    ///
    /// 为什么不是"两个账域":链身份/槽号/引用计数都是**两 rank 共用一份**
    /// (同一 slot 号在两侧池里有同形页)⇒ 一条链只能有一个宿主席位;
    /// 用槽内平面区分 rank,账仍然一本(预算 = 两 rank 合计)。
    pub(crate) fn open_planes(cfg: KvBlockConfig, planes: usize) -> StoreResult<Self> {
        Self::open_planes_inner(cfg, planes, None)
    }

    /// **共享宿主档构造块账房**：`host_bytes` 仍是总预算（`cfg.host_bytes` 必须 ≤ 总账），
    /// 真实占用记在 `shared` 这一本跨账域账上。
    pub(crate) fn open_planes_shared(
        cfg: KvBlockConfig,
        planes: usize,
        shared: crate::tier::shared_budget::SharedTierBudgetRef,
    ) -> StoreResult<Self> {
        Self::open_planes_inner(cfg, planes, Some(shared))
    }

    fn open_planes_inner(
        cfg: KvBlockConfig,
        planes: usize,
        shared: Option<crate::tier::shared_budget::SharedTierBudgetRef>,
    ) -> StoreResult<Self> {
        if planes == 0 {
            return Err(StoreError::Invariant(
                "宿主账房平面数为 0(TP world 至少 1)".into(),
            ));
        }
        if cfg.block_tokens == 0 || cfg.block_bytes == 0 {
            return Err(StoreError::Invariant(format!(
                "KV 块账房几何非法:slots={} block_tokens={} block_bytes={}",
                cfg.slots, cfg.block_tokens, cfg.block_bytes
            )));
        }
        Ok(Self {
            // **缓存容量 = store 自决**(单源;见 `CachePolicy`):份额 × 设备池
            // + 宿主槽全额(跨层索引:沉到宿主的条目仍占名额)。
            kv: KvStore::new(
                cfg.slots,
                cfg.block_tokens,
                cfg.block_bytes,
                match cfg.cache {
                    CachePolicy::Off => 0,
                    CachePolicy::Cap(n) => n,
                    CachePolicy::Share { permille } => {
                        if permille == 0 {
                            0
                        } else {
                            let dev = (cfg.slots as u128 * permille as u128 / 1000) as usize;
                            let page = cfg.block_bytes.saturating_mul(planes);
                            let host_slots = if cfg.host_bytes > 0 && page > 0 {
                                cfg.host_bytes / page
                            } else {
                                0
                            };
                            dev.max(1) + host_slots
                        }
                    }
                },
            ),
            host: match shared {
                Some(b) => HostTier::new_shared(cfg.block_bytes.saturating_mul(planes), b)?,
                None => HostTier::new(cfg.block_bytes.saturating_mul(planes), cfg.host_bytes)?,
            },
            layout: None,
            layout_peer: None,
            ops: KvBlockOps::default(),
            class: cfg.class,
            label: cfg.label,
            planes,
        })
    }

    /// 宿主账域的平面数(= TP world;1 = 单卡)。
    pub fn planes(&self) -> usize {
        self.planes
    }

    /// 宿主**单链条目**的字节(= `planes ×` 单页字节)。
    pub(crate) fn host_slot_bytes(&self) -> usize {
        self.host.block_bytes()
    }

    /// **注册 peer 平面布局**(TP;`planes > 1` 必调 —— 未注册 = 组片时响亮拒)。
    ///
    /// 校验与 `attach_pool` 同律:两平面的单块字节必须相等(否则同一链的
    /// 两半大小不同 ⇒ 宿主槽内偏移错位)。
    pub fn attach_pool_peer(&mut self, layout: PoolLayout) -> StoreResult<u64> {
        let want = self.kv.block_bytes();
        let got = layout.slot_bytes();
        if got != want {
            return Err(StoreError::Invariant(format!(
                "peer 池布局单块字节不符:布局 {got} ≠ 账房 {want}(TP 两 rank 的页必须同形)"
            )));
        }
        let epoch = layout.epoch;
        self.layout_peer = Some(layout);
        Ok(epoch)
    }

    /// 某平面的片规格(0 = 本 rank;>0 = peer)。
    fn pieces_at(&self, plane: usize) -> StoreResult<&[PieceSpec]> {
        let l = if plane == 0 {
            self.layout.as_ref()
        } else {
            self.layout_peer.as_ref()
        };
        let l = l.ok_or_else(|| {
            StoreError::Invariant(format!(
                "KV 块账房平面 {plane} 的池布局未注册(TP 档 engine 必须调 attach_pool_peer)"
            ))
        })?;
        Ok(&l.pieces)
    }

    /// **注册池布局**(boot 一次;id 级)。`epoch` 单调增即可(用调用方给的值)。
    ///
    /// 校验:布局的单块字节必须等于构造块账房时的 `block_bytes`(否则宿主缓冲与设备页
    /// 不同尺寸 ⇒ 换出必错;此处**响亮拒**,不留隐患)。
    pub fn attach_pool(&mut self, layout: PoolLayout) -> StoreResult<u64> {
        let want = self.kv.block_bytes();
        let got = layout.slot_bytes();
        if got != want {
            return Err(StoreError::Invariant(format!(
                "池布局单块字节不符:布局 {got} ≠ 账房 {want}(检查每页字节/层数/量化档)"
            )));
        }
        let epoch = layout.epoch;
        self.layout = Some(layout);
        Ok(epoch)
    }

    /// 已注册布局的代数(`None` = 未注册)。
    pub(crate) fn layout_epoch(&self) -> Option<u64> {
        self.layout.as_ref().map(|l| l.epoch)
    }

    /// 块类。
    pub fn class(&self) -> BlockClass {
        self.class
    }

    /// 单块设备字节。
    pub fn slot_bytes(&self) -> usize {
        self.kv.block_bytes()
    }

    /// 单块 token 数。
    pub fn block_tokens(&self) -> usize {
        self.kv.block_tokens()
    }

    // ───────────────────────── 控制面(同步、零设备 I/O) ─────────────────────────

    /// 前缀命中(**engine 侧的三元组**:块数 / 逐块设备槽 / 内容身份链)。
    /// `slot = None` = 内容在宿主层,由 engine 在段边界回灌(S3-3b)。
    ///
    /// 命中面含宿主承载格(`slot = None`)时**响亮拒** —— 回灌未接线(S3-3b)之前,
    /// 宁可整条不复用,也不静默少用几块(设计卷 §10.4 律⑤)。
    pub fn match_prefix(&mut self, tokens: &[u32]) -> StoreResult<ChainHit> {
        self.match_prefix_tagged(tokens, &[])
    }

    /// 同 [`Self::match_prefix`],但带**逐块多模态指纹**(图像内容)。
    ///
    /// 引擎侧带图请求**必须**走本口 —— 否则换一张截图(占位符字面相同)会被判
    /// 成同一条链,直接复用上一条请求的图像 KV(2026-11-03 定谳)。
    pub fn match_prefix_tagged(
        &mut self,
        tokens: &[u32],
        tags: &[crate::kv::BlockTag],
    ) -> StoreResult<ChainHit> {
        let pm: PrefixMatch = self.kv.match_prefix_tagged(tokens, tags);
        if pm.matched_blocks == 0 {
            return Ok(ChainHit::default());
        }
        let slots: Vec<Option<u32>> = pm.blocks.iter().map(|b| b.slot).collect();
        let hashes = pm.blocks.iter().map(|b| b.chain).collect();
        Ok(ChainHit {
            matched_blocks: pm.matched_blocks,
            slots,
            hashes,
        })
    }

    /// **纯查询命中**（不 touch/不记 hit-miss）：plan_* 零副作用路径用。
    pub fn lookup_prefix_tagged(
        &self,
        tokens: &[u32],
        tags: &[crate::kv::BlockTag],
    ) -> StoreResult<ChainHit> {
        let pm: PrefixMatch = self.kv.lookup_prefix_tagged(tokens, tags);
        if pm.matched_blocks == 0 {
            return Ok(ChainHit::default());
        }
        let slots: Vec<Option<u32>> = pm.blocks.iter().map(|b| b.slot).collect();
        let hashes = pm.blocks.iter().map(|b| b.chain).collect();
        Ok(ChainHit {
            matched_blocks: pm.matched_blocks,
            slots,
            hashes,
        })
    }

    /// 块表增长（**纯分配**；腾位已归 engine 的 `StoreHook::Acquire(Grow)`）。
    ///
    /// 池不足 ⇒ 响亮 `Exhausted`（带链名）；不再逐缓存、不再丢宿主副本。
    /// `ops.ensure_evicted` 因此应恒为 0；非零 = 同步驱逐回归。
    pub fn ensure_for_len(&mut self, table: &mut Vec<u32>, target_len: usize) -> StoreResult<()> {
        let r = self.kv.ensure_for_len(table, target_len);
        owl_shared::log_debug!(
            "kv-move",
            "kv_blocks-ensure target={target_len} table={} ok={} free={}",
            table.len(),
            r.is_ok(),
            self.kv.slots_free()
        );
        r.map_err(|e| match e {
            StoreError::Exhausted(m) => StoreError::Exhausted(format!("{} 链:{m}", self.label)),
            other => other,
        })
    }

    /// 压力驱逐产出宿主条目 = 内容整体淘汰:把宿主副本**真的丢掉**(S3-3b 宿主面在位)。
    /// **树变更的统一收尾**(两笔宿主账一起清;四处登记入口共用)。
    ///
    /// 为什么必须收成一口:2026-10-24 的"粘性毒化"案就是**入口各写各的收尾**
    /// 写漏了一笔 —— `register_chain_owned`(turn 收口的生产入口)只清了
    /// `evicted`,漏了 `host_drop`,于是"块沉宿主 → 同前缀重算重绑"留下幽灵
    /// 副本 ⇒ 之后每次下沉 `host.land` 撞「块 … 已在宿主层」⇒ 每个 turn 全灭。
    /// 判据:
    /// - `evicted` 里 `slot = None` 的条目 = 离树时载体在宿主 ⇒ 副本要丢;
    /// - `host_drop` = 同身份**重绑到设备新槽**时的旧宿主副本(幽灵)⇒ 必须当场丢。
    fn finish_tree_update(&mut self, up: &CacheUpdate) -> StoreResult<()> {
        self.drop_host_evicted(&up.evicted)?;
        self.drop_host_chains(&up.host_drop)?;
        Ok(())
    }

    fn drop_host_evicted(&mut self, evicted: &[(ChainHash, Option<u32>)]) -> StoreResult<()> {
        let mut missing = 0usize;
        for (chain, slot) in evicted {
            if slot.is_none() {
                // **宿主副本该丢还是要丢，只是「缺失」计数要看盘上有没有**
                // （2026-12-03）：跳过 `host.evict` 会把陈旧宿主副本留尸
                // ⇒ 下一次同身份落地撞 `host_duplicate_landings`（实测 501）。
                let disk_backed = self.kv.is_disk_backed(*chain);
                match self.host.evict(*chain) {
                    Ok(_) => {}
                    // 删除语义是幂等:树说宿主但副本已不在 ⇒ 内容已丢,删条目仍是对的。
                    // 不许静默:"宿主副本缺失"计数 + 一条 WARN(2026-10-25 粘性毒化案)。
                    // 盘上有副本 ⇒ 本来就没有宿主副本,不算缺失。
                    Err(StoreError::Unknown(_)) => {
                        if !disk_backed {
                            missing += 1;
                        }
                    }
                    Err(e) => return Err(e),
                }
            }
        }
        self.note_host_drop_missing(missing);
        Ok(())
    }

    /// **取走离树孤儿**（盘上仍有副本的块身份；`StoreCore` 出账 + engine 删文件）。
    pub(crate) fn take_disk_orphans(&mut self) -> Vec<ChainHash> {
        self.kv.take_disk_orphans()
    }

    /// **盘层副本标记**（由 `StoreCore` 的盘层 commit 调用；树上的载体事实）。
    pub(crate) fn set_disk_backed(&mut self, chain: ChainHash, on_disk: bool) {
        self.kv.set_disk_backed(chain, on_disk);
    }

    /// 该块盘上是否有副本（诊断/对账口径）。
    pub fn is_disk_backed(&self, chain: ChainHash) -> bool {
        self.kv.is_disk_backed(chain)
    }

    /// 宿主层是否开启(0 = 关层)。
    pub fn host_enabled(&self) -> bool {
        !self.host.is_disabled()
    }

    /// 宿主层驻留字节。
    pub(crate) fn host_used_bytes(&self) -> usize {
        self.host.used_bytes()
    }

    /// **取走宿主层内容**(S6:溢写到磁盘时把 RAM 块交给调用方)。
    /// 不在宿主 = `Unknown`(响亮;调用方据此判"本来就不在")。
    pub fn host_take(&mut self, chain: ChainHash) -> StoreResult<crate::tier::host::HostBlock> {
        self.host.take(chain)
    }

    /// **放回宿主层内容**(溢写失败的回滚口 / 磁盘回填的落点)。
    pub fn host_put(&mut self, chain: ChainHash, buf: crate::tier::host::HostBlock) -> StoreResult<()> {
        self.host.put(chain, buf)
    }

    /// **丢掉一块的宿主副本**（内容真丢；缓冲进空转表复用）。
    ///
    /// 与 `drop_cached` 的区别：只动宿主层，不摘树条目（调用方自己决定树账）。
    pub fn evict_host_copy(&mut self, chain: ChainHash) -> StoreResult<usize> {
        self.host.evict(chain)
    }

    /// 内容是否在宿主层(不判设备)。
    pub fn host_contains(&self, chain: ChainHash) -> bool {
        self.host.get(chain).is_some()
    }

    /// 无设备绑定的树条目（Host/Disk 候选；宿主对账用）。
    pub(crate) fn unbound_keys(&self) -> Vec<ChainHash> {
        self.kv.unbound_keys()
    }

    /// 丢一条树条目（宿主副本已先由调用方处理）。
    pub(crate) fn drop_entry(&mut self, chain: ChainHash) -> StoreResult<Option<Option<u32>>> {
        self.kv.drop_entry(chain)
    }

    /// **只读宿主副本**(S6.2 checkpoint 的复制语义;不搬内容 —— 与
    /// `host_take` 相对:"备份"不该把运行期驻留抽走，否则下一个 turn 命中
    /// 就要多付一次 H2D)。
    pub fn host_block(&self, chain: ChainHash) -> Option<&crate::tier::host::HostBlock> {
        self.host.get(chain)
    }

    /// 宿主层**同身份重复落地**次数(账漂指纹;0 = 两个账域账一直对齐)。
    ///
    /// 它不是错误(同身份 = 同内容 ⇒ 落地可幂等合并),而是**上游漏了
    /// 旧副本清理**的现场证据 —— 非零就应当案。
    pub fn host_duplicate_landings(&self) -> u64 {
        self.host.duplicate_landings()
    }

    /// **放入宿主层并摘掉设备绑定**(S6:盘层搬运的两端都走这里)。
    ///
    /// 与 `host_put` 的区别:后者只动宿主账(内容身份已 `slot = None` 时用);
    /// 本方法把**设备绑定里的槽还给池**(否则同内容在设备与宿主各占一份,
    /// 账目与容量双双失真)。
    ///
    /// **失败前置**（F12）：先 `host.put` 落内容/宿主账，再 `mark_host` 摘绑定
    /// 并还槽。第二步失败 = 宿主已有副本、设备绑定仍在 ⇒ 同一内容双份占用；
    /// 错误原样上抛（不许吞），调用方按“下沉未完成”整笔回滚/收摊。
    pub fn put_host(&mut self, chain: ChainHash, buf: crate::tier::host::HostBlock) -> StoreResult<()> {
        self.host.put(chain, buf)?;
        // 第二步失败 = 宿主已有副本、设备绑定仍在（错误必须上抛，不许吞）。
        let old_slot = self.kv.mark_host(chain)?;
        if let Some(slot) = old_slot {
            owl_shared::log_debug!("kv-move", "put_host: {chain:?} 摘设备槽 {slot} 并归还池");
        }
        Ok(())
    }

    /// **整链搬盘候选**(S6.1;引擎/计划面共用):`(链尾, 整链块数, last_use)`。
    /// 只出"**整链都在宿主**"的链(半链无复用价值)。
    pub fn host_chain_candidates(&self, protect: &[ChainHash]) -> Vec<(ChainHash, usize, u64)> {
        self.kv
            .host_chain_candidates(protect)
            .into_iter()
            .filter(|(tail, _, _)| self.chain_fully_on_host(*tail))
            .collect()
    }

    /// **宿主层候选**(S6:溢写到磁盘的取料面):树里 `slot = None` 的**叶**,
    /// 按最老在前(策略序由调用方出)。返回 `(链, last_use)`。
    pub fn host_candidates(&self, protect: &[ChainHash], limit: usize) -> Vec<ChainHash> {
        let mut c = self.kv.evict_candidates(protect);
        c.retain(|x| x.tier == crate::tier::Tier::Host);
        c.sort_by_key(|x| x.last_use);
        c.into_iter()
            .take(limit)
            .filter_map(|x| x.chain)
            .filter(|tail| self.chain_fully_on_host(*tail))
            .collect()
    }

    /// **宿主层削减候选**(从最冷链尾向内)。
    ///
    /// 与 [`KvStore::host_prune_candidates`] 的区别只有一条：树里 `slot = None`
    /// 还可能是**盘上-only**（没有宿主副本，削它腾不出宿主槽却会丢内容）。
    /// 这里逐块判 `host_contains`，从链尾向内收集真宿主块，遇设备块/盘上-only/
    /// 保护块即停。
    ///
    /// **部分链照样是候选**（2026-12-03 修正）：要求"整链都在宿主"会把
    /// 宿主里最常见的形态（尾在宿主、前缀在设备）整条排除 ⇒ 宿主满了却没有
    /// 任何可削面 ⇒ `land` 直接 `共享宿主层越界` 500（fork 用例现场）。
    /// 削减只删**宿主副本**，设备前缀不动，所以半链削尾是安全且必要的活性阀门。
    pub(crate) fn host_prune_candidates(&self, protect: &[ChainHash], limit: usize) -> Vec<ChainHash> {
        if limit == 0 {
            return Vec::new();
        }
        let mut leaves: Vec<(ChainHash, u64)> = self
            .kv
            .evict_candidates(protect)
            .into_iter()
            .filter_map(|c| c.chain.map(|h| (h, c.last_use)))
            .collect();
        leaves.sort_by_key(|(_, t)| *t);
        let mut out: Vec<ChainHash> = Vec::new();
        let mut seen: std::collections::BTreeSet<ChainHash> = std::collections::BTreeSet::new();
        for (leaf, _) in leaves {
            if out.len() >= limit {
                break;
            }
            for b in self.kv.chain_of(leaf).into_iter().rev() {
                if out.len() >= limit {
                    break;
                }
                if b.slot.is_some() || protect.contains(&b.chain) || !self.host_contains(b.chain) {
                    break; // 设备块 / 保护段 / 盘上-only：再往上不属于"冷宿主面"
                }
                if seen.insert(b.chain) {
                    out.push(b.chain);
                }
            }
        }
        out
    }

    /// **整链内容都在宿主层**（树 `slot=None` 还不够：盘上-only 的条目也是
    /// `slot=None`，必须以宿主副本是否存在为准）。
    fn chain_fully_on_host(&self, tail: ChainHash) -> bool {
        self.kv
            .chain_of(tail)
            .iter()
            .all(|b| self.host.get(b.chain).is_some())
    }

    /// **可溢写到磁盘的宿主块候选**（只出账，不做 I/O）。
    ///
    /// 与 [`Self::host_prune_candidates`] 同一条“最冷链尾向内”次序，但只返回
    /// **宿主副本确实在场**的块（树里 `slot=None` 也可能是盘上-only）；调用方
    /// 应逐块执行 host→disk 溢写，再回头做设备→宿主下沉。这样宿主满时先落盘，
    /// 不再把冷 KV 直接 drop。
    pub(crate) fn host_spill_candidates(&self, protect: &[ChainHash], limit: usize) -> Vec<ChainHash> {
        if limit == 0 {
            return Vec::new();
        }
        self.kv
            .host_spill_candidates(protect)
            .into_iter()
            .filter(|c| self.host_contains(*c))
            .take(limit)
            .collect()
    }

    /// **宿主层让位**(执行面兜底;纯内存,无 I/O):按"最冷链尾向内"真丢内容,
    /// 直到腾出 `need` 个宿主槽(或没有可削的面)。
    ///
    /// 为什么要有这一口(2026-10-20 双卡 1M 后遗症):计划面按"宿主有位"出票,
    /// 而宿主满时旧链的宿主副本**没人逐** ⇒ `lend_slots` 撞 `Exhausted` ⇒
    /// 整个 turn 失败(实测第二个长 turn:上一 turn 的宿主块一直躺着)。
    /// 计划面负责**经济性**(优先搬盘、其次丢最冷),这里负责**活性**
    /// (计划失准时不许硬崩)。与状态快照域 `plan_snap_offload`(宿主满 ⇒ 先逐最冷)
    /// 同一条政策。
    ///
    /// 返回真删的块数(0 = 没有可削的面 ⇒ 调用方照旧响亮拒)。
    pub fn host_relieve(&mut self, need: usize, protect: &[ChainHash]) -> StoreResult<usize> {
        if need == 0 {
            return Ok(0);
        }
        let victims = self.kv.host_prune_candidates(protect, need);
        let mut n = 0usize;
        for c in victims {
            match self.drop_cached(c) {
                Ok(()) => n += 1,
                // 判与删之间被搬回设备(`Busy`)= 跳过该条(不是错误)
                Err(StoreError::Busy(_)) => {}
                // A7：会话账里残留了已不在树/账的旧块身份。宿主让位目标是
                // “腾位”，不是校验所有旧身份；跳过该条，别把整个 idle
                // offload 拖成 500。
                Err(StoreError::Unknown(_)) => {
                    owl_shared::metrics::with_metrics_store(|m| {
                        m.counter_add("store.host.relieve_unknown", 1, file!(), line!());
                    });
                }
                Err(e) => return Err(e),
            }
        }
        if n > 0 {
            self.ops.host_relief_blocks += n as u64;
        }
        Ok(n)
    }

    /// 宿主层**还能装几个链块**(预算 − 驻留 − 空转缓冲;关层 = 0)。
    ///
    /// **单位 = 宿主槽**(= `planes × 单页字节`,TP2 就是两个 rank 各半页);
    /// 旧实现除的是 `kv.block_bytes()`(单平面页)—— TP 档把可容槽数**高估
    /// world 倍** ⇒ 计划按"有位"出票、`lend_slots` 走到一半才撞 `Exhausted`
    /// (双卡 1M 后第二个长 turn 的硬错就是这样来的,§23.11)。
    pub fn host_free_slots(&self) -> StoreResult<usize> {
        self.host.free_slots()
    }

    /// **释放本账域的空转缓冲**（跨账域让位；共享档会把预算真正还给总账）。
    pub(crate) fn host_drop_free(&mut self) {
        self.host.drop_free();
    }

    /// **宿主让位计数**(执行面兜底真删的块数;>0 = 计划面曾乐观/滞后)。
    pub fn host_relief_blocks(&self) -> u64 {
        self.ops.host_relief_blocks
    }

    /// 记录宿主让位实际丢掉的 KV 块数（commit 现场调用；统计口径同 `host_relieve`）。
    pub(crate) fn record_host_relief(&mut self, n: usize) {
        if n > 0 {
            self.ops.host_relief_blocks += n as u64;
        }
    }

    /// **宿主副本缺失**计数(幂等删除;>0 = 树账说宿主、内容已不在)。
    pub fn host_drop_missing(&self) -> u64 {
        self.ops.host_drop_missing
    }

    /// 宿主层预算(字节;0 = 关层)。
    pub fn host_budget_bytes(&self) -> usize {
        self.host.budget_bytes()
    }

    /// 宿主层总槽数(= 预算 / 单宿主块字节;0 = 关层)。
    pub(crate) fn host_total_slots(&self) -> usize {
        self.host
            .budget_bytes()
            .checked_div(self.host.block_bytes().max(1))
            .unwrap_or(0)
    }

    /// 共享宿主预算句柄（`None` = 本账域独占）。
    pub(crate) fn shared_host_budget(&self) -> Option<&crate::tier::shared_budget::SharedTierBudgetRef> {
        self.host.shared_budget()
    }

    /// 宿主层**空转缓冲**字节(真实 RAM;报告必须算上 —— 已 acquire 未 put 的池租约)。
    pub fn host_free_bytes(&self) -> usize {
        self.host.free_bytes()
    }

    /// 前缀缓存探针计数(命中/未命中入账;命中面查询后调用)。
    pub(crate) fn note_probe(&mut self, hit: bool) {
        self.kv.note_probe(hit);
    }

    /// 一条链的块数(诊断/报告;不在账 = 0)。
    pub fn chain_len(&self, chain: ChainHash) -> usize {
        self.kv.chain_len(chain)
    }

    /// **会话归属**(0 = 无归属;仅诊断)。
    pub fn session_of(&self, chain: ChainHash) -> u64 {
        self.kv.session_of(chain)
    }

    /// **块在链上的深度**(1 = 根块;同会话内深度大者先逐)。
    pub fn depth_of(&self, chain: ChainHash) -> usize {
        self.kv.depth_of(chain)
    }

    /// **绑定归属**(增量登记/回灌路径:已知块身份)。
    pub fn set_owner(&mut self, session: u64, chains: &[ChainHash]) {
        self.kv.set_owner(session, chains);
    }

    /// **带归属的链登记**(turn 收口;会话感知淘汰的唯一写入口)。
    ///
    /// 与 [`KvBlockStore::register_chain`] 同款收尾(**两条都不能省**):
    /// - `drop_host_evicted`:被容量逐出的宿主条目 ⇒ 宿主副本一起丢;
    /// - `drop_host_chains`:同身份**重绑到新设备槽** ⇒ 旧的宿主副本是幽灵,
    ///   必须当场丢。
    ///
    /// ⚠️ 2026-10-24 定谳:本口原先**只做了第一条**(兄弟口 `register_chain` /
    /// `register_chain_inc` 两条都做),而它正是 turn 收口的生产入口
    /// (`engine/src/exec/turn_end.rs`)⇒ 块下沉到宿主后若被重算并重绑设备,
    /// 宿主副本留尸 ⇒ 之后每次下沉 `host.land` 必撞「块 … 已在宿主层」,
    /// 且 `land` 半途失败 ⇒ `unbind` 不执行 ⇒ 双驻留原地不动 ⇒
    /// **此后每个 turn 全灭**(粘性毒化,须重启才解)。回归门(在库、可红可绿):
    /// `crates/store/tests/store_e2e.rs::owned_recompute_leaves_no_host_ghost`;
    /// 账漂指纹:`HostTier::duplicate_landings` → `/debug/vram` 的
    /// `kv.host_duplicate_landings`(非零 = 某个登记入口又在留尸)。
    pub fn register_chain_owned(
        &mut self,
        tokens: &[u32],
        table: &[u32],
        session: u64,
    ) -> StoreResult<CacheUpdate> {
        self.register_chain_owned_tagged(tokens, table, session, &[])
    }

    /// 同 [`Self::register_chain_owned`],但带逐块多模态指纹。
    pub(crate) fn register_chain_owned_tagged(
        &mut self,
        tokens: &[u32],
        table: &[u32],
        session: u64,
        tags: &[crate::kv::BlockTag],
    ) -> StoreResult<CacheUpdate> {
        let up = self
            .kv
            .register_chain_owned_tagged(tokens, table, session, tags)?;
        self.finish_tree_update(&up)?;
        Ok(up)
    }

    /// **整链块身份**(从根到 `tail`;S6.1 的"整链溢写"与磁盘回填都用它)。
    pub fn chain_blocks(&self, tail: ChainHash) -> Vec<ChainHash> {
        self.kv
            .chain_of(tail)
            .into_iter()
            .map(|b| b.chain)
            .collect()
    }

    /// **链上分叉节点的边界偏移**（token offset，页对齐；快照锶点输入）。
    pub(crate) fn fork_boundaries(&self, tail: ChainHash, page: usize) -> Vec<usize> {
        self.kv.fork_boundaries(tail, page)
    }

    /// **链尾最后 `max_blocks` 个设备块**（Host 尾段票执行面）。
    /// 只取 `slot.is_some()`，避免把已在宿主的块算进要搬的段。
    pub fn tail_device_blocks(&self, tail: ChainHash, max_blocks: usize) -> Vec<ChainHash> {
        let mut out: Vec<ChainHash> = self
            .kv
            .chain_of(tail)
            .iter()
            .rev()
            .filter(|b| b.slot.is_some())
            .take(max_blocks)
            .map(|b| b.chain)
            .collect();
        out.reverse();
        out
    }

    /// **整链还留在设备上的块数**(= 一次整链下沉要借几个宿主槽；
    /// `None` = 本链不可整条下沉，与 [`crate::kv::plan_offload`] 同判据)。
    pub(crate) fn chain_dev_span(&self, tail: ChainHash) -> Option<usize> {
        self.kv.chain_down_span(tail)
    }

    /// **从链尾向内连续在宿主的块数**（宿主腾位的整枝票长）。
    pub(crate) fn host_droppable_tail_span(&self, tail: ChainHash) -> usize {
        // 从尾向内连续**真有宿主内容**的块；盘上-only 的 `slot=None` 不算。
        self.kv
            .chain_of(tail)
            .iter()
            .rev()
            .take_while(|b| self.host.get(b.chain).is_some())
            .count()
    }

    /// **从链尾向内连续可丢的设备块数**（`prune_branch` 的真实可达长度）。
    ///
    /// 计划器的整枝 `span` 必须与本值取小：分叉点之上可能还有被会话钉住的
    /// 块（2026-11-08 池毒化），越过它就会本拍过度承诺。
    pub(crate) fn droppable_tail_span(&self, tail: ChainHash) -> usize {
        self.kv.droppable_tail_span(tail)
    }

    /// 整块前缀的内容身份(身份原语的账房面出口;engine 播种链游标 / 测试)。
    pub fn tail_hash(&self, tokens: &[u32], full_blocks: usize) -> Option<ChainHash> {
        self.kv.tail_hash(tokens, full_blocks)
    }

    /// 同 [`Self::tail_hash`],但带逐块多模态指纹(图像链身份的唯一正确入口)。
    pub fn tail_hash_tagged(
        &self,
        tokens: &[u32],
        full_blocks: usize,
        tags: &[crate::kv::BlockTag],
    ) -> Option<ChainHash> {
        self.kv.tail_hash_tagged(tokens, full_blocks, tags)
    }

    /// 块账统计(内容身份树 + 槽池面;报告面单一真源)。
    pub fn kv_stats(&self) -> crate::kv::KvStats {
        self.kv.stats()
    }

    /// **可直接搬动的设备面字节**(S3b §23.2):设备绑定且**引用数 = 1** 的块
    /// (纯缓存面;被任何会话链/活跃 turn 持着的块不算)。
    ///
    /// 为什么是真源而不是"池实占 − 活跃实占":
    /// - 活跃面与 idle 会话**都拿会话引用** ⇒ 字节相减会把 idle 会话持着的
    ///   历史算成可动,而 `chain_down_span`/`ensure_offloadable` 会 Busy
    ///   ⇒ 准入就会先把话说满(`EvictThen`)再搬不动(退回 `Exhausted`)。
    /// - 这里把"能不能搬"的真判据(引用数)直接当账——两个数不再两套口径。
    ///
    /// 注:idle 会话持着的历史在本实现里也算"不可动"(目标模型 §2.3 里它
    /// 应该可动 —— 那条律等"会话引用 ≠ 活跃引用"拆分刀)。
    pub fn movable_bytes(&self) -> usize {
        self.kv.movable_bytes()
    }

    /// **池实占字节**(槽账真源:已用槽 × 块字节;S3b §23.2)。
    ///
    /// 为什么不看 [`Self::kv_stats`] 的 `gpu_bytes`:那是**树里绑定条目**的面 ——
    /// 尾部不满一块的前缀(`tokens.len()/page` 截断)不进树,但槽已经占了;
    /// 准入按"绑定面"算就会**少算实占**(实测:8 会话占满 8 槽,绑定面只 6 块)。
    pub(crate) fn occupied_bytes(&self) -> usize {
        let used = self.kv.slots_total().saturating_sub(self.kv.slots_free());
        used * self.kv.block_bytes()
    }

    /// 链名(诊断/拒发文案)。
    pub fn label(&self) -> &'static str {
        self.label
    }

    /// **驱逐一块**(内容真丢;引用必须为 1 ⇒ 活跃面 = `Busy` 响亮拒)。
    /// 设备条目:移条目 + 还槽;宿主条目:丢副本 + 移条目。
    ///
    /// **多步顺序与失败前置**（F12，本函数无事务对象，靠顺序守恒）：
    /// - `Gpu`：先校验 `refs == 1`，再 `drop_entry`（内部 `decref`）。引用已被
    ///   校验为 1 ⇒ `decref` 在结构上不会失败；若池账已坏，`Invariant` 上抛，
    ///   此时树已摘、槽未还 —— 这是账失衡的**终态**，调用方必须停机/重建，
    ///   不许当作可重试错误（重试只会把坏账再动一遍）。
    /// - `Host`：先 `host.evict`（丢宿主副本），再 `drop_entry`。第二步失败 =
    ///   内容已丢但树仍指向宿主 ⇒ 同样是不变量失守；函数不吞错，交给上层收摊。
    /// - `Disk`：只摘树条目；盘副本由盘层单独 `commit_evict` 管理（本函数不动文件）。
    pub fn drop_cached(&mut self, chain: ChainHash) -> StoreResult<()> {
        match self.kv.locate(chain) {
            Some(crate::tier::Tier::Gpu) => {
                let slot = self.kv.bound_slot(chain)?;
                let refs = self.kv.slot_refs(slot);
                if refs != 1 {
                    return Err(StoreError::Busy(format!(
                        "块 {chain:?}(槽 {slot})引用 {refs} > 1,不可驱逐(活跃面)"
                    )));
                }
                let removed = self.kv.drop_entry(chain)?; // 内部 decref ⇒ 槽回池
                if removed.is_none() {
                    return Err(StoreError::Invariant(format!(
                        "drop_cached: 块 {chain:?} 定位为 Gpu 但树条目已消失"
                    )));
                }
            }
            Some(crate::tier::Tier::Host) => {
                // 宿主副本已不在 = 目标状态已达成（2026-10-25 粘性毒化案）。
                // **不能 `?` 提前返回**：那会把树条目留在 Host 层，制造
                // “树说宿主、内容不在”的幽灵；下一次 `store_load` 才以
                // “回灌前置 … 不在宿主层”整发 500。这里幂等删树。
                // 副本照丢（防留尸），缺失计数看盘上有没有（2026-12-03）。
                let disk_backed = self.kv.is_disk_backed(chain);
                match self.host.evict(chain) {
                    Ok(_) => {}
                    Err(StoreError::Unknown(_)) => {
                        if !disk_backed {
                            self.note_host_drop_missing(1);
                        }
                    }
                    Err(e) => return Err(e),
                }
                if self.kv.drop_entry(chain)?.is_none() {
                    return Err(StoreError::Invariant(format!(
                        "drop_cached: 块 {chain:?} 定位为 Host 但树条目已消失"
                    )));
                }
            }
            Some(crate::tier::Tier::Disk) => {
                if self.kv.drop_entry(chain)?.is_none() {
                    return Err(StoreError::Invariant(format!(
                        "drop_cached: 块 {chain:?} 定位为 Disk 但树条目已消失"
                    )));
                }
            }
            None => return Err(StoreError::Unknown(format!("块 {chain:?} 不在账里"))),
        }
        Ok(())
    }

    /// 自由槽数(engine 保洁水位用)。
    /// 树条目数 / 容量上限 / 设备槽总量(诊断三连;**P1 收尾**留的口:
    /// 树只能从根连续匹配,容量把根裁掉 = 跨重启复用面归零)。
    pub fn tree_len(&self) -> usize {
        self.kv.tree_len()
    }
    /// 树容量上限(诊断;与 [`Self::tree_len`] 配一对)。
    pub fn tree_cap(&self) -> usize {
        self.kv.tree_cap()
    }

    /// 空闲槽位总数(账本视图;不触发任何回收)。
    pub fn slots_free(&self) -> usize {
        self.kv.slots_free()
    }

    /// 槽总容量。
    pub fn slots_total(&self) -> usize {
        self.kv.slots_total()
    }

    /// **链级卸载候选**(§14.6 链级卸载律)—— 按**链尾新鲜度**出**整条链**。
    ///
    /// 为什么不是叶:前缀匹配**从链头开始走**;只沉链尾 ⇒ 下次命中根本走不到
    /// 那块(它不在命中面里)⇒ 对复用零贡献、回灌永不触发(实测现场:第 4 轮
    /// `pending=0` —— 被沉的那块是**生成段碎块**,不在 89-token 前缀里)。
    ///
    /// 出票条件(整条一起,半截不出票 —— 见 `KvStore::chain_down_span`):
    /// 1. 链尾可以是 Host（部分链已下沉）；只要设备上仍有可搬前缀，
    ///    `chain_down_span` 就返回设备块数；
    /// 2. 链上每块都可达身份证(`chain_down_span = Some`);
    /// 3. 未被 `protect`。
    ///
    /// `budget_slots` = 期望腾出的**设备槽数**(按链累计;一条链可能超出预算,
    /// 因为粒度就是链)。返回按链尾 LRU 升序(最冷在前)。
    pub fn chain_offload_candidates(
        &self,
        protect: &[ChainHash],
        budget_slots: usize,
    ) -> Vec<ChainCand> {
        self.chain_offload_candidates_impl(Some(protect), budget_slots)
    }

    /// **软保护候选**：保护块不再让整链消失；仍返回链尾候选，
    /// 由计划器给 `EvictCandidate.protect_weight`，Host/Disk 可降级，
    /// Drop 再由 `protected_tail_span` 截断。
    pub(crate) fn chain_offload_candidates_soft(&self, budget_slots: usize) -> Vec<ChainCand> {
        self.chain_offload_candidates_impl(None, budget_slots)
    }

    fn chain_offload_candidates_impl(
        &self,
        protect: Option<&[ChainHash]>,
        budget_slots: usize,
    ) -> Vec<ChainCand> {
        let mut leaves = match protect {
            Some(p) => self.kv.evict_candidates(p),
            None => self.kv.evict_candidates(&[]),
        };
        // **部分链的树尾可以在 Host**（2026-12-03 LRU 现场）：
        // 一段链已下沉到 Host 后，树叶是 Host、设备上只剩前缀；它仍是
        // 可下沉候选（`chain_down_span` 会返回设备前缀块数）。旧实现按
        // `tier == Gpu` 预过滤，把这类冷链整条跳过 ⇒ 后登记的 B 反而先走，
        // 违反 LRU。全 Host / 全 Disk 的叶由 `chain_down_span == None` 自然排除。
        leaves.sort_by_key(|x| x.last_use);
        let mut out = Vec::new();
        let mut got = 0usize;
        for c in leaves {
            let Some(tail) = c.chain else { continue };
            let Some(dev_blocks) = self.kv.chain_down_span(tail) else {
                continue;
            };
            let chain = self.kv.chain_of(tail);
            // 硬档：protect 是**块级**语义：链上任意一块被保护，整链不下沉。
            // 软档（protect=None）不在这里砍，交给 score / Drop 底线。
            if let Some(p) = protect {
                if chain.iter().any(|b| p.contains(&b.chain)) {
                    continue;
                }
            }
            let head = chain.first().map(|b| b.chain).unwrap_or(tail);
            out.push(ChainCand {
                tail,
                head,
                dev_blocks,
                blocks: chain.len(),
                last_use: c.last_use,
            });
            got += dev_blocks;
            if got >= budget_slots {
                break;
            }
        }
        out
    }

    /// **可整枝塌缩的块数**(纯读;计划器给 Drop 票定 `span` 用)。
    pub(crate) fn collapsible_span(&self, tail: crate::utils::id::ChainHash) -> usize {
        self.kv.collapsible_span(tail)
    }

    /// **整会话分支塌缩**（T4；见 [`KvStore::prune_session`]）。
    ///
    /// 宿主副本按**实际被丢的块身份**清理（不能按整树扫描：会误伤别的会话）。
    pub fn prune_session(&mut self, session: u64, max_blocks: usize) -> StoreResult<usize> {
        self.prune_session_to_depth(session, 0, max_blocks)
    }

    /// **保留锚点前缀的整会话分支塌缩**（T4；见
    /// [`KvStore::prune_session_to_depth`]）。
    pub fn prune_session_to_depth(
        &mut self,
        session: u64,
        keep_blocks: usize,
        max_blocks: usize,
    ) -> StoreResult<usize> {
        let dropped = self
            .kv
            .prune_session_to_depth(session, keep_blocks, max_blocks)?;
        for chain in &dropped {
            match self.host.evict(*chain) {
                Ok(_) => {}
                Err(crate::utils::error::StoreError::Unknown(_)) => {}
                Err(e) => return Err(e),
            }
        }
        Ok(dropped.len())
    }

    /// **整枝塌缩**(批量过期;宿主副本一并丢)。见 [`KvStore::prune_branch`]。
    pub fn prune_branch(
        &mut self,
        tail: crate::utils::id::ChainHash,
        max_blocks: usize,
    ) -> StoreResult<usize> {
        // 宿主副本要按**丢弃前**的链序清(root→tail;`.rev()` = 叶→根)
        let chain: Vec<crate::utils::id::ChainHash> =
            self.kv.chain_of(tail).iter().map(|b| b.chain).collect();
        let dropped = self.kv.prune_branch(tail, max_blocks)?;
        self.drop_host_prefix(&chain, dropped)?;
        Ok(dropped)
    }

    fn drop_host_prefix(
        &mut self,
        chain: &[crate::utils::id::ChainHash],
        dropped: usize,
    ) -> StoreResult<()> {
        for h in chain.iter().rev().take(dropped) {
            match self.host.evict(*h) {
                Ok(_) => {}
                Err(crate::utils::error::StoreError::Unknown(_)) => {}
                Err(e) => return Err(e),
            }
        }
        Ok(())
    }

    /// **废弃链身份**(前缀无感删除;见 [`KvStore::drop_chain`])。
    ///
    /// 宿主副本一并丢掉(内容已被原地改写 ⇒ 再回灌就是错值)。
    pub fn drop_chain(&mut self, chain: crate::utils::id::ChainHash) -> StoreResult<bool> {
        let dropped = self.kv.drop_chain(chain)?;
        if dropped {
            // 宿主副本**不在场是常态**(多数块只住设备)⇒ Unknown 幂等,不许冒泡
            match self.host.evict(chain) {
                Ok(_) => {}
                Err(crate::utils::error::StoreError::Unknown(_)) => {}
                Err(e) => return Err(e),
            }
        }
        Ok(dropped)
    }

    /// **仅无活跃引用的叶可 Drop**（宿主副本一并丢）。
    pub fn drop_leaf_unowned(&mut self, chain: crate::utils::id::ChainHash) -> StoreResult<bool> {
        let dropped = self.kv.drop_leaf_unowned(chain)?;
        if dropped {
            match self.host.evict(chain) {
                Ok(_) => {}
                Err(crate::utils::error::StoreError::Unknown(_)) => {}
                Err(e) => return Err(e),
            }
        }
        Ok(dropped)
    }

    /// 登记一条链(turn 收口;缓存取一份绑定引用)。
    ///
    /// ⚠️ 登记**内部会因容量驱逐**(`cache_cap`)—— 被逐的宿主条目必须把宿主副本
    /// 一起丢掉(`ensure_for_len` 那条路有,这里原先漏了:副本留尸)。
    pub fn register_chain(&mut self, tokens: &[u32], table: &[u32]) -> StoreResult<CacheUpdate> {
        self.register_chain_tagged(tokens, table, &[])
    }

    /// 同 [`Self::register_chain`],但带逐块多模态指纹。
    pub fn register_chain_tagged(
        &mut self,
        tokens: &[u32],
        table: &[u32],
        tags: &[crate::kv::BlockTag],
    ) -> StoreResult<CacheUpdate> {
        let up = self.kv.register_chain_tagged(tokens, table, tags)?;
        self.finish_tree_update(&up)?;
        Ok(up)
    }

    /// 归还会话块表。
    /// **无设备绑定的链登记**(S6.1:启动按盘上索引重建树)。
    pub fn register_chain_offloaded(
        &mut self,
        tokens: &[u32],
    ) -> StoreResult<Vec<crate::utils::id::ChainHash>> {
        self.register_chain_offloaded_tagged(tokens, &[])
    }

    /// 同 [`Self::register_chain_offloaded`]，但带逐块指纹（盘索引重建用）。
    pub(crate) fn register_chain_offloaded_tagged(
        &mut self,
        tokens: &[u32],
        tags: &[crate::kv::BlockTag],
    ) -> StoreResult<Vec<crate::utils::id::ChainHash>> {
        let (inserted, evicted) = self.kv.register_chain_offloaded_tagged(tokens, tags)?;
        if !evicted.is_empty() {
            self.ops.tree_evicted += evicted.len() as u64;
        }
        // 同款收尾:被逐条目若载体在宿主(slot=None),宿主副本必须一起丢,
        // 否则留尸 ⇒ 同身份日后 `host.land` 撞「已在宿主层」(2026-10-24 案)。
        self.drop_host_evicted(&evicted)?;
        Ok(inserted)
    }

    /// **增量链登记**(B-3e-2 第 2b 项;见 [`KvStore::register_chain_inc`])。
    ///
    /// 与全量登记同款收尾:被逐的宿主条目 + 重绑的幽灵宿主副本都要丢掉
    /// (`core` 侧的旧版漏了这两步 ⇒ 宿主副本留尸;2026-10-20 收口)。
    pub fn register_chain_inc(
        &mut self,
        parent0: ChainHash,
        blocks: &[(&[u32], u32)],
    ) -> StoreResult<crate::kv::CacheUpdate> {
        self.register_chain_inc_tagged(parent0, blocks, &[])
    }

    /// 同 [`Self::register_chain_inc`],但带逐块多模态指纹。
    pub(crate) fn register_chain_inc_tagged(
        &mut self,
        parent0: ChainHash,
        blocks: &[(&[u32], u32)],
        tags: &[crate::kv::BlockTag],
    ) -> StoreResult<crate::kv::CacheUpdate> {
        let up = self.kv.register_chain_inc_tagged(parent0, blocks, tags)?;
        self.finish_tree_update(&up)?;
        Ok(up)
    }

    /// 丢掉一批**宿主副本**(内容已重绑设备或已离树)。
    ///
    /// 删除是**幂等**的:副本本就不在 = 目标状态已达成(2026-10-25 粘性毒化
    /// 案:回灌失败丢内容后,下一次树更新必在 `host_drop` 撞 Unknown,旧实现
    /// 让每个后续 turn 全灭)。"不在"不静默:计入 `host_drop_missing` + WARN;
    /// 真错误(尺寸/预算等)仍上抛。
    fn drop_host_chains(&mut self, chains: &[ChainHash]) -> StoreResult<()> {
        let mut missing = 0usize;
        for chain in chains {
            // 同 `drop_host_evicted`：副本照丢，只有「缺失」计数看盘。
            let disk_backed = self.kv.is_disk_backed(*chain);
            match self.host.evict(*chain) {
                Ok(_) => {}
                Err(StoreError::Unknown(_)) => {
                    if !disk_backed {
                        missing += 1;
                    }
                }
                Err(e) => return Err(e),
            }
        }
        self.note_host_drop_missing(missing);
        Ok(())
    }

    /// "宿主副本缺失"合计(WARN + 计数一次;`drop_host_*` 共用)。
    fn note_host_drop_missing(&mut self, n: usize) {
        if n == 0 {
            return;
        }
        self.ops.host_drop_missing += n as u64;
        // **不再每批 WARN**（2026-11-28 治理）：disk-only 树条目（slot=None）
        // 也会走到这里；删除是正确的幂等收尾，不是每次都要人工介入的故障。
        // 计数仍在 `/debug/vram` / `KvBlockStats.host_drop_missing` 可见；只有
        // 首次/累计到 1024 的整数倍时升 WARN，避免刷屏。
        let total = self.ops.host_drop_missing;
        if total >= 1024 && total / 1024 != (total.saturating_sub(n as u64)) / 1024 {
            owl_shared::log_warn!(
                "store",
                "宿主副本缺失 {n} 块(树账说宿主/盘、内容已不在 ⇒ 幂等删除;累计 {total})—— \
                 上游曾有内容丢失/账漂,查回灌失败与 plan_onload 回滚"
            );
        } else {
            owl_shared::log_info!(
                "store",
                "宿主副本缺失 {n} 块(幂等删除;累计 {total}，计数见 /debug/vram)"
            );
        }
    }

    /// 释放整张表的引用(表回空;与逐块 `release` 同源)。
    pub fn release_table(&mut self, table: &mut Vec<u32>) -> StoreResult<()> {
        self.kv.release_table(table)
    }

    /// **swap 提交**：A 设备 → 宿主，B 宿主 → A 的槽（原子换绑）。
    ///
    /// `out_host` = 已装 A 内容的暂存宿主块；`in_host` = 已读出 B 的
    /// 原宿主缓冲（换入后回收）。槽引用数不 decref/incref。
    pub fn commit_swap(
        &mut self,
        out: &[(ChainHash, u32)],
        incoming: &[ChainHash],
        out_host: SlotTable,
        in_host: SlotTable,
    ) -> StoreResult<()> {
        if out.len() != incoming.len() {
            return Err(StoreError::Invariant(format!(
                "swap 提交数不等:out {} / in {}",
                out.len(),
                incoming.len()
            )));
        }
        let out_bufs = out_host.into_slots();
        if out_bufs.len() != out.len() {
            return Err(StoreError::Invariant(format!(
                "swap out 槽台 {} ≠ 块 {}",
                out_bufs.len(),
                out.len()
            )));
        }
        // B 已 H2D 到设备，原宿主缓冲不再需要：先释放它们的共享预算，
        // 空出的预算正好落 A 的临时块。
        for buf in in_host.into_slots() {
            let _ = buf.into_bytes();
        }
        // 先落 A 的宿主内容；再原子换绑。
        let items: Vec<(ChainHash, crate::tier::host::HostBlock)> = out
            .iter()
            .zip(out_bufs)
            .map(|((hash, _), buf)| (*hash, buf))
            .collect();
        self.host.land(items)?;
        for (i, (out_hash, slot)) in out.iter().enumerate() {
            self.kv.swap_bind(*out_hash, incoming[i], *slot)?;
        }
        self.ops.offloads += out.len() as u64;
        self.ops.onloads += incoming.len() as u64;
        Ok(())
    }

    /// 引用加一(前缀复用)。
    pub fn incref(&mut self, slot: u32) -> StoreResult<()> {
        self.kv.incref(slot)
    }

    /// 槽引用数(诊断/前置判定:下沉前必须知道"是不是只有会话持着")。
    pub fn slot_refs(&self, slot: u32) -> u32 {
        self.kv.slot_refs(slot)
    }

    /// **引用减一**(B-3e-2 第 2 项:会话放手一块 —— 下沉前的必经步)。
    /// 归零 = 槽回自由队列(**不要**在这里放给未持有者:账由 `KvStore` 判)。
    pub fn decref(&mut self, slot: u32) -> StoreResult<()> {
        self.kv.decref(slot)
    }

    /// 驱逐候选(叶 + 未保护;策略由调用方出序)。
    pub fn evict_candidates(&self, protect: &[ChainHash]) -> Vec<EvictCandidate> {
        self.kv.evict_candidates(protect)
    }

    /// 设备叶是否**缓存独占**(`refs == 1`)⇒ 可作为 Drop 候选。
    ///
    /// `evict_candidates` 只保证"叶 + 未保护";活跃 turn/会话持着的块
    /// `refs > 1`，plan 若把它们列入 Drop 票，执行侧只会 `Busy` 跳过 ——
    /// 这是 plan 级过度承诺。本方法把该前置条件显式化。
    pub(crate) fn device_leaf_is_cache(&self, chain: ChainHash) -> bool {
        self.kv
            .bound_slot(chain)
            .map(|slot| self.kv.slot_refs(slot) == 1)
            .unwrap_or(false)
    }

    /// 一块现在在哪(不在账里 = 响亮拒)。
    pub(crate) fn touch_chains(&mut self, chains: &[ChainHash]) {
        self.kv.touch_chains(chains);
    }

    /// 查询块当前载体（设备槽 / 宿主 / 磁盘）；不在账则报错。
    pub fn carrier_of(&self, chain: ChainHash) -> StoreResult<Carrier> {
        match self.kv.locate(chain) {
            Some(crate::tier::Tier::Gpu) => Ok(Carrier::Device(self.kv.bound_slot(chain)?)),
            Some(crate::tier::Tier::Host) => Ok(Carrier::Host),
            Some(crate::tier::Tier::Disk) => Ok(Carrier::Disk),
            None => Err(StoreError::Unknown(format!("块 {chain:?} 不在账里"))),
        }
    }

    /// **树形引用归因**（T0/T1；纯读）。
    pub(crate) fn tree_account(&self) -> crate::kv::TreeAccount {
        self.kv.tree_account()
    }

    /// 可直接 Drop 的设备叶字节（T1 账）。
    pub fn evictable_leaf_bytes(&self) -> usize {
        self.kv.evictable_leaf_bytes()
    }

    /// 整枝塌缩可执行上界字节（T1 账）。
    pub fn executable_bytes(&self) -> usize {
        self.kv.executable_bytes()
    }

    /// **槽引用 / 可下沉性诊断**(纯读;`/debug/vram` 用)。
    pub fn kv_diag(&self) -> KvDiag {
        self.kv.diag()
    }

    /// 报告。
    pub fn report(&self) -> KvBlockStats {
        let kv = self.kv.stats();
        KvBlockStats {
            class: self.class,
            epoch: self.layout_epoch(),
            block_bytes: self.kv.block_bytes(),
            block_tokens: self.kv.block_tokens(),
            slots_total: kv.slots_total,
            slots_free: kv.slots_free,
            cached_blocks: kv.cached_blocks,
            host_blocks: kv.host_blocks,
            disk_blocks: 0,
            gpu_bytes: kv.gpu_bytes,
            occupied_bytes: self.occupied_bytes(),
            movable_bytes: self.movable_bytes(),
            host_bytes: self.host.used_bytes(),
            host_budget_bytes: self.host.budget_bytes(),
            ops: self.ops,
        }
    }

    /// 片段列表(内部;换出换回用)。
    fn pieces(&self) -> StoreResult<&[PieceSpec]> {
        self.layout
            .as_ref()
            .map(|l| l.pieces.as_slice())
            .ok_or_else(|| {
                StoreError::Invariant(
                    "KV 块账房未注册池布局(engine 应在 boot 调 attach_pool)".into(),
                )
            })
    }
}

/// 命中面(engine 侧三元组;三者同序同长)。
#[derive(Clone, Debug, Default)]
pub struct ChainHit {
    /// 命中整块数。
    pub matched_blocks: usize,
    /// 逐块设备槽(逻辑序)。`None` = 内容在**宿主层**(S3-3b:由 engine 在段边界
    /// 调 `onload_block` 回灌,不再"整条拒")。
    pub slots: Vec<Option<u32>>,
    /// 内容身份链(快照键的真源)。
    pub hashes: Vec<ChainHash>,
}

impl ChainHit {
    /// 全部命中块都已设备驻留?
    pub fn all_resident(&self) -> bool {
        self.slots.iter().all(|s| s.is_some())
    }

    /// 需回灌的块身份(逻辑序;S3-3b 的 engine 入口)。
    pub fn pending_host(&self) -> Vec<ChainHash> {
        self.slots
            .iter()
            .zip(&self.hashes)
            .filter(|(s, _)| s.is_none())
            .map(|(_, h)| *h)
            .collect()
    }
}

// ───────────────────────────── 数据面(自由函数) ─────────────────────────────

// ─────────────────── 搬运计划 / 记账(纯 host;§21 裁决)───────────────────
//
// **store 不做 I/O**(连 `face` 都不认):它只出**计划**(算片 + 借宿主台)与**记账**
// (落账 / 摘绑定 / 回滚)。搬运由 **engine 编排**:取计划 → `face.swap` → 回执 → 记账。
// 形态律:
// - `plan_*` 纯 host(任意时刻可调,只动账与内存;组片走注册的布局);
// - `commit_*` 纯 host(搬运成功后回账);
// - `abort_*` 纯 host(搬运失败后回滚 —— **内容已随命令消失 ⇒ 条目一并删**,不留假账)。

/// **换出计划**(纯 host;不碰 face)。
#[allow(dead_code)] // 低层/测试内部 API：公开面收窄后仅内部或诊断路径使用
pub struct OutPlan {
    /// 逐块(身份, 原设备槽) —— 记账与回滚用。
    pub blocks: Vec<(ChainHash, u32)>,
    /// 设备 → 连接器的片,**每平面一组**(单卡 = 1 组;TP = world 组,
    /// 每组用本 rank 的块 id ⇒ 不能靠偏移平移)。
    pub pieces: Vec<Vec<SwapPiece>>,
    /// 宿主侧槽台(engine 原箱交给 `face.swap`,回执后交还 [`commit_offload`])。
    pub table: SlotTable,
}

/// **逐块下沉计划**(B-3e-2;2026-10-18):给定"调用方已决定沉下去"的块清单,
/// **逐块**出票 —— 与链级 [`plan_offload`] 的两处粗化正相反:
///
/// | 维度 | 链级 `plan_offload(tail)` | 逐块 `plan_offload_blocks(chains)` |
/// |---|---|---|
/// | 单位 | **整条链**(root→tail,all-or-nothing) | **逐块**(给了哪些就办哪些) |
/// | 活跃引用 | **一块活跃 ⇒ 整链否决**(`Busy`) | 活跃块**跳过并记因**,不连坐别的块 |
///
/// 为什么要它:活跃会话的链**部分宿主驻留**是单卡长 ctx(G1 262k)的前置 ——
/// 工作集(W)留设备、被选择层踢出的块沉走;链级票做不到这件事。
///
/// **前置(调用方职责)**:要让某块可沉,必须先**释放会话对它的引用**
/// (`decref`;否则 `refs != 1`,该块会被记成 [`SkipWhy::LiveRefs`] 跳过)。
/// 这正是"占位 + 回灌"流程里会话表改写成占位符那一步在账上的对应动作。
///
/// 纯 host(算片 + 借台);无票块**不影响**有票块;全无票 ⇒ `blocks` 为空、
/// 不借宿主台(调用方零副作用即可早退)。
pub fn plan_offload_blocks(
    kv_blocks: &KvBlockStore,
    chains: &[ChainHash],
) -> StoreResult<BlockOutPlan> {
    kv_blocks.pieces()?; // 未注册布局 = 先拒
    let mut blocks: Vec<(ChainHash, u32)> = Vec::new();
    let mut skipped: Vec<(ChainHash, SkipWhy)> = Vec::new();
    for c in chains {
        match kv_blocks.kv.locate(*c) {
            None => skipped.push((*c, SkipWhy::Unknown)),
            Some(crate::tier::Tier::Host) => skipped.push((*c, SkipWhy::AlreadyHost)),
            Some(crate::tier::Tier::Disk) => skipped.push((*c, SkipWhy::Unknown)), // S6 未接线
            Some(crate::tier::Tier::Gpu) => {
                // 逐块判活跃(链级票在这一步是"整链否决")
                match kv_blocks.kv.bound_slot(*c) {
                    Ok(slot) if kv_blocks.kv.slot_refs(slot) == 1 => blocks.push((*c, slot)),
                    Ok(_) => skipped.push((*c, SkipWhy::LiveRefs)),
                    Err(_) => skipped.push((*c, SkipWhy::Unknown)),
                }
            }
        }
    }
    if blocks.is_empty() {
        return Ok(BlockOutPlan {
            blocks,
            pieces: (0..kv_blocks.planes).map(|_| Vec::new()).collect(),
            table: SlotTable::new(Vec::new()),
            skipped,
        });
    }
    let pieces = (0..kv_blocks.planes)
        .map(|p| out_pieces(kv_blocks, &blocks, p))
        .collect::<StoreResult<Vec<_>>>()?;
    Ok(BlockOutPlan {
        blocks,
        pieces,
        table: SlotTable::new(Vec::new()),
        skipped,
    })
}

/// 逐块下沉的显式宿主槽台预留。
pub fn begin_offload_blocks(
    kv_blocks: &mut KvBlockStore,
    plan: &mut BlockOutPlan,
) -> StoreResult<()> {
    if plan.table.len() == plan.blocks.len() && !plan.blocks.is_empty() {
        return Ok(());
    }
    let bufs = kv_blocks.host.lend_slots(plan.blocks.len())?;
    plan.table = SlotTable::new(bufs);
    Ok(())
}

/// **宿主占位符**(B-3e-2):会话块表里表示"该块内容在宿主层、无设备槽"的哨兵。
///
/// 为什么需要它:部分驻留档下链上会**出洞**(块被下沉),而会话块表是 `Vec<u32>`
/// 槽号数组 —— 洞必须有明确编码才会被响亮拒(而不是当页号 0 静默读错页)。
/// 引擎侧同名常量 = `engine::scheduler::PENDING_LOAD_PLACEHOLDER`(同值 `u32::MAX`;
/// 两侧同源,store 侧只提供判定函数,不依赖 engine)。
pub const HOST_PLACEHOLDER: u32 = u32::MAX;

/// 是不是宿主占位符。
#[inline]
pub fn is_host_placeholder(slot: u32) -> bool {
    slot == HOST_PLACEHOLDER
}

/// 逐块下沉计划(见 [`plan_offload_blocks`])。
pub struct BlockOutPlan {
    /// 有票的块(身份, 原设备槽) —— 交给 [`commit_offload`] / [`abort_offload`]。
    pub blocks: Vec<(ChainHash, u32)>,
    /// 设备 → 连接器的片,**每平面一组**(单卡 = 1 组;TP = world 组,
    /// 每组用本 rank 的块 id ⇒ 不能靠偏移平移)。
    pub pieces: Vec<Vec<SwapPiece>>,
    /// 宿主侧槽台(engine 原箱交给 `face.swap`)。
    pub table: SlotTable,
    /// **无票块 + 原因**(报告面:**不**否决有票块 —— 这正是本函数存在的理由)。
    pub skipped: Vec<(ChainHash, SkipWhy)>,
}

impl BlockOutPlan {
    /// 有票块数。
    pub fn len(&self) -> usize {
        self.blocks.len()
    }
    /// 一块都没票(调用方可零副作用早退)。
    pub fn is_empty(&self) -> bool {
        self.blocks.is_empty()
    }
}

/// **逐块只读出片计划**（S6.2：主动 checkpoint 的取料面）。
///
/// 与 [`plan_offload_blocks`] 的三处差别（**故意的**）：
/// 1. **不做 `refs` 策略**：checkpoint 的对象是**活跃 session 的块**
///    （`refs == 2`，旧票会记成 `LiveRefs` 跳过）；
/// 2. **只读**：engine 拿到槽台 → 写盘 → [`recycle_read_plan`] 归还缓冲；
///    块仍绑原设备槽、宿主副本不动（**复制语义**，不是搬家）；
/// 3. 非设备驻留（宿主/盘/洞）一律 `NotOnDevice` —— 宿主副本由调用方直接
///    clone，盘上的直接跳过，链上有洞的由调用方**停止前缀推进**。
pub struct ReadPlan {
    /// 有票块（与 `blocks` 同序）。
    pub chains: Vec<ChainHash>,
    /// （块身份, 原设备槽）—— 只读，不交给 `commit_offload`。
    pub blocks: Vec<(ChainHash, u32)>,
    /// 设备 → 连接器的片，**每平面一组**。
    pub pieces: Vec<Vec<SwapPiece>>,
    /// 宿主侧槽台（engine 交给 `face.swap` 后逐槽读字节）。
    pub table: SlotTable,
    /// 跳过的块 + 原因（报告面）。
    pub skipped: Vec<(ChainHash, SkipWhy)>,
}

impl ReadPlan {
    /// 有计划块数。
    pub fn len(&self) -> usize {
        self.blocks.len()
    }
    /// 一块都没票（调用方可零副作用早退）。
    pub fn is_empty(&self) -> bool {
        self.blocks.is_empty()
    }
}

/// **逐块只读出片**（见 [`ReadPlan`]）。纯 host、零 I/O、**不改任何账**。
pub fn plan_read_blocks(kv_blocks: &KvBlockStore, chains: &[ChainHash]) -> StoreResult<ReadPlan> {
    kv_blocks.pieces()?; // 未注册布局 = 先拒
    let mut blocks: Vec<(ChainHash, u32)> = Vec::new();
    let mut skipped: Vec<(ChainHash, SkipWhy)> = Vec::new();
    for c in chains {
        match kv_blocks.kv.locate(*c) {
            None => skipped.push((*c, SkipWhy::Unknown)),
            Some(crate::tier::Tier::Gpu) => match kv_blocks.kv.bound_slot(*c) {
                Ok(slot) => blocks.push((*c, slot)),
                Err(_) => skipped.push((*c, SkipWhy::Unknown)),
            },
            // 宿主/盘都不是"错"，只是不在这条只读路径上
            Some(_) => skipped.push((*c, SkipWhy::NotOnDevice)),
        }
    }
    if blocks.is_empty() {
        return Ok(ReadPlan {
            chains: Vec::new(),
            blocks,
            pieces: (0..kv_blocks.planes).map(|_| Vec::new()).collect(),
            table: SlotTable::new(Vec::new()),
            skipped,
        });
    }
    let pieces = (0..kv_blocks.planes)
        .map(|p| out_pieces(kv_blocks, &blocks, p))
        .collect::<StoreResult<Vec<_>>>()?;
    Ok(ReadPlan {
        chains: blocks.iter().map(|(c, _)| *c).collect(),
        blocks,
        pieces,
        table: SlotTable::new(Vec::new()),
        skipped,
    })
}

/// 只读拷贝的显式宿主槽台预留。
pub fn begin_read_blocks(kv_blocks: &mut KvBlockStore, plan: &mut ReadPlan) -> StoreResult<()> {
    if plan.table.len() == plan.blocks.len() && !plan.blocks.is_empty() {
        return Ok(());
    }
    let bufs = kv_blocks.host.lend_slots(plan.blocks.len())?;
    plan.table = SlotTable::new(bufs);
    Ok(())
}

/// 归还只读计划的宿主缓冲（内容已消费完；**调用方传入 swap 回执的槽台**）。
/// **不**解绑、不改层账。
pub fn recycle_read_plan(kv_blocks: &mut KvBlockStore, table: SlotTable) {
    kv_blocks.host.recycle_many(table.into_slots());
}

/// 逐块下沉里**跳过**一块的原因(报告面;由账直接判,不靠调用方猜)。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SkipWhy {
    /// 不在缓存树里(传错身份 / 已被驱逐)。
    Unknown,
    /// 内容已在宿主层(重复请求;幂等跳过)。
    AlreadyHost,
    /// 设备块引用 > 1(仍有会话表持有)⇒ 调用方忘了先 `decref`。
    LiveRefs,
    /// **不在设备层**(宿主/盘/洞)—— 只读路径的正常跳过;
    /// 与 `Unknown` 分开是为了报告面能区分"链上有洞"与"身份不存在"。
    NotOnDevice,
}

/// **回灌计划**(纯 host):宿主内容取出 + 设备槽分配 + 组片。
pub struct InPlan {
    /// 待回灌的块身份(与 `slots` 同序)。
    pub chains: Vec<ChainHash>,
    /// 新分配的设备槽(同序)。
    pub slots: Vec<u32>,
    /// 连接器 → 设备的片(**每平面一组**)。
    pub pieces: Vec<Vec<SwapPiece>>,
    /// 宿主侧槽台(engine 交给 `face.swap(In, …)`)。
    pub table: SlotTable,
}

/// **换出计划**:整条链(§14.6 粒度律)—— 先整条校验(`chain_down_span`)再算片;
/// 已在宿主的块**幂等跳过**(同链/他链已搬走它)。
/// 活跃面(设备块引用 > 1)或无可搬块 ⇒ `Busy`(**零副作用**,调用方跳过该条)。
#[allow(dead_code)] // 低层/测试内部 API：公开面收窄后仅内部或诊断路径使用
pub fn plan_offload(kv_blocks: &KvBlockStore, tail: ChainHash) -> StoreResult<OutPlan> {
    kv_blocks.pieces()?; // 未注册布局 = 先拒
    kv_blocks.kv.chain_down_span(tail).ok_or_else(|| {
        StoreError::Busy(format!(
            "链 {tail:?} 不可整条下沉(链尾不在账 / 有设备块引用 > 1 / 全链已在宿主)"
        ))
    })?;
    let chain = kv_blocks.kv.chain_of(tail);
    let mut blocks: Vec<(ChainHash, u32)> = Vec::new();
    for b in &chain {
        if b.slot.is_some() {
            blocks.push((b.chain, kv_blocks.kv.bound_slot(b.chain)?));
        }
    }
    if blocks.is_empty() {
        return Err(StoreError::Busy(format!("链 {tail:?} 没有可搬的设备块")));
    }
    let pieces = (0..kv_blocks.planes)
        .map(|p| out_pieces(kv_blocks, &blocks, p))
        .collect::<StoreResult<Vec<_>>>()?;
    // 纯计划：宿主槽台由 `begin_offload` 显式借；plan 不碰宿主账。
    Ok(OutPlan {
        blocks,
        pieces,
        table: SlotTable::new(Vec::new()),
    })
}

/// 显式借宿主暂存槽台（begin 阶段副作用；失败零半态）。
#[allow(dead_code)] // 低层/测试内部 API：公开面收窄后仅内部或诊断路径使用
pub fn begin_offload(kv_blocks: &mut KvBlockStore, plan: &mut OutPlan) -> StoreResult<()> {
    if plan.table.len() == plan.blocks.len() && !plan.blocks.is_empty() {
        return Ok(());
    }
    let bufs = kv_blocks.host.lend_slots(plan.blocks.len())?;
    plan.table = SlotTable::new(bufs);
    Ok(())
}

/// **换出记账**(搬运成功后调用;纯 host):内容装回宿主层 + 摘绑定还槽 + 计数。
pub fn commit_offload(
    kv_blocks: &mut KvBlockStore,
    blocks: &[(ChainHash, u32)],
    table: SlotTable,
) -> StoreResult<usize> {
    let n = blocks.len();
    let items: Vec<(ChainHash, HostBlock)> = blocks
        .iter()
        .map(|(c, _)| *c)
        .zip(table.into_slots())
        .collect();
    // **活性兜底（W2, 2026-10-28）**：宿主预算被**别的会话 / 在飞批次**占满时，
    // `land` 会以「宿主层越界 …（需先驱逐）」响亮拒 ⇒ 整发 500（实测现场 = 255k
    // 会话第 2 轮追加，过账 16 MiB）。
    //
    // 为什么在这里而不是在计划面：计划面（`plan_capacity`）只能算**当时**的余量；
    // 下沉是**分离式**的（`swap_out_begin` 发出命令就返回，`commit` 晚一拍收口），
    // 在飞批次的宿主缓冲已经借出、既不在 `resident` 也不在 `free` ⇒ 账面上看不见。
    // ⇒ 落地前**再问一次**，越界就按与 `plan_capacity` **同一条政策**先逐最冷
    // （保护本批链：它们的内容马上要落宿主，让位不能反手删掉已在宿主的那几块），
    // 然后照常落。没有可削的面时仍由 `land` 响亮拒（不静默）。
    let fresh = items
        .iter()
        .filter(|(c, _)| !kv_blocks.host_contains(*c))
        .count();
    let deficit = kv_blocks.host.land_deficit(fresh, items.len());
    if deficit > 0 {
        let protect: Vec<ChainHash> = blocks.iter().map(|(c, _)| *c).collect();
        let dropped = kv_blocks.host_relieve(deficit, &protect)?;
        if dropped > 0 {
            owl_shared::log_warn!(
                "store",
                "宿主让位:下沉落地前先逐最冷 {dropped} 块(缺口 {deficit};\n                 计划面未预见 —— 在飞下沉批次占着借台)"
            );
        }
    }
    kv_blocks.host.land(items)?;
    for (chain, _) in blocks {
        kv_blocks.kv.unbind(*chain)?; // 摘绑定 + 还槽(缓存那份引用随绑定一起还)
    }
    kv_blocks.ops.offloads += n as u64;
    kv_blocks.ops.offload_bytes += (n * kv_blocks.slot_bytes()) as u64;
    kv_blocks.ops.offload_batches += 1;
    owl_shared::log_debug!(
        "kv-move",
        "commit-offload n={n} slots_free={} host_used={} tree={}",
        kv_blocks.slots_free(),
        kv_blocks.host_used_bytes(),
        kv_blocks.kv_stats().cached_blocks
    );
    Ok(n)
}

/// **换出回滚**(搬运失败后调用;纯 host):内容已随命令消失 ⇒ **条目一并删**
/// (留着 `slot = None` 的条目就是假账,下次回灌必 `Unknown`)。
/// 槽台随失败的 connector 一起消失(内存释放),不在此回收。
/// 不短路:每条都走完(半删 = 假账);返回第一处错误(`drop_entry` 的错 = 池引用账失衡)。
pub fn abort_offload(kv_blocks: &mut KvBlockStore, blocks: &[(ChainHash, u32)]) -> StoreResult<()> {
    // begin 借出的宿主槽台随失败的 connector 消失；归还 outstanding 计数，
    // 防止预算被幽灵占用。
    kv_blocks.host.cancel_staging(blocks.len());
    // 显式循环而不是 `try_fold`：后者遇错即停，会留下半删账。
    let mut first = Ok(());
    for (chain, _) in blocks {
        let r = kv_blocks.kv.drop_entry(*chain).map(|_| ());
        if first.is_ok() {
            first = r;
        }
    }
    first
}

/// **回灌计划**(纯 host):逐块取宿主内容 → 分配槽 → 组片。
/// 任一环节失败即回滚已做的部分(**宿主内容放回** / 槽归还),不留半态。
///
/// ⚠️ 2026-10-25 定谳:旧版在失败回滚时把**已取出的宿主缓冲丢进小决池**
/// (`recycle_many`)—— 内容没了但树条目仍是 `slot = None`(宿主驻留)⇒
/// 之后任何 `drop_host_evicted` / `drop_cached` 都撞「块 … 不在宿主层」,
/// **一个 turn 失败后整台粘性毒化**(只能重启)。根因就是这里:
/// 回灌失败时(i)宿主内容必须原样放回,(ii)不能用 recycle(那是“丢弃”语义)。
/// 回归门:`plan_onload_slot_exhaustion_keeps_host_content`。
pub fn plan_onload(kv_blocks: &KvBlockStore, chains: &[ChainHash]) -> StoreResult<InPlan> {
    if chains.is_empty() {
        return Ok(InPlan {
            chains: Vec::new(),
            slots: Vec::new(),
            pieces: (0..kv_blocks.planes).map(|_| Vec::new()).collect(),
            table: SlotTable::new(Vec::new()),
        });
    }
    kv_blocks.pieces()?; // 未注册布局 = 先拒
                         // 纯预检：槽够、所有身份真在宿主层；不 take/不分配。
    if kv_blocks.kv.slots_free() < chains.len() {
        return Err(StoreError::Exhausted(format!(
            "回灌计划槽不足:需 {} / 空闲 {}（先腾设备槽再回灌）",
            chains.len(),
            kv_blocks.kv.slots_free()
        )));
    }
    for c in chains {
        if !kv_blocks.host_contains(*c) {
            return Err(StoreError::Unknown(format!("块 {c:?} 不在宿主层")));
        }
    }
    Ok(InPlan {
        chains: chains.to_vec(),
        slots: Vec::new(),
        pieces: (0..kv_blocks.planes).map(|_| Vec::new()).collect(),
        table: SlotTable::new(Vec::new()),
    })
}

/// 显式占用宿主内容 + 分配设备槽 + 组片（begin 阶段副作用；失败自回滚）。
pub fn begin_onload(kv_blocks: &mut KvBlockStore, plan: InPlan) -> StoreResult<InPlan> {
    let chains = plan.chains;
    if chains.is_empty() {
        return Ok(InPlan {
            chains,
            slots: Vec::new(),
            pieces: (0..kv_blocks.planes).map(|_| Vec::new()).collect(),
            table: SlotTable::new(Vec::new()),
        });
    }
    kv_blocks.pieces()?;
    if kv_blocks.kv.slots_free() < chains.len() {
        return Err(StoreError::Exhausted(format!(
            "回灌计划槽不足:需 {} / 空闲 {}（先腾设备槽再回灌）",
            chains.len(),
            kv_blocks.kv.slots_free()
        )));
    }
    let mut bufs: Vec<HostBlock> = Vec::with_capacity(chains.len());
    for (i, c) in chains.iter().enumerate() {
        match kv_blocks.host.take(*c) {
            Ok(b) => bufs.push(b),
            Err(e) => {
                let rb = put_back_host(kv_blocks, &chains[..i], bufs);
                return Err(finish_rollback("回灌计划·宿主取块", e, rb));
            }
        }
    }
    let mut slots: Vec<u32> = Vec::with_capacity(chains.len());
    for _ in &chains {
        match kv_blocks.kv.alloc_slot() {
            Ok(s) => slots.push(s),
            Err(e) => {
                let rb =
                    release_slots(kv_blocks, &slots).and(put_back_host(kv_blocks, &chains, bufs));
                return Err(finish_rollback("回灌计划·槽分配", e, rb));
            }
        }
    }
    let planes: Vec<(ChainHash, u32)> = chains.iter().copied().zip(slots.iter().copied()).collect();
    let pieces = match (0..kv_blocks.planes)
        .map(|p| in_pieces(kv_blocks, &planes, 0, p))
        .collect::<StoreResult<Vec<_>>>()
    {
        Ok(p) => p,
        Err(e) => {
            let rb = release_slots(kv_blocks, &slots).and(put_back_host(kv_blocks, &chains, bufs));
            return Err(finish_rollback("回灌计划·组片", e, rb));
        }
    };
    Ok(InPlan {
        chains,
        slots,
        pieces,
        table: SlotTable::new(bufs),
    })
}

/// 回灌计划失败时把**已取出的宿主内容原样放回**。
/// 放不回 = 真不变量违反(响亮;不许吞):树条目将变成“宿主驻留但内容不在”的假账。
fn put_back_host(
    kv_blocks: &mut KvBlockStore,
    chains: &[ChainHash],
    bufs: Vec<HostBlock>,
) -> StoreResult<()> {
    for (c, b) in chains.iter().zip(bufs) {
        kv_blocks.host.put(*c, b).map_err(|e| {
            StoreError::Invariant(format!(
                "回灌计划回滚失败:宿主内容放不回 {c:?}(树将留假账):{e}"
            ))
        })?;
    }
    Ok(())
}

/// **回灌记账**(搬运成功后调用;纯 host):缓冲回池 + 绑定回设备(引用 +1)+ 计数。
/// 返回与入参**同序**的槽(调用方写回块表)。
pub fn commit_onload(
    kv_blocks: &mut KvBlockStore,
    chains: &[ChainHash],
    slots: &[u32],
    table: SlotTable,
) -> StoreResult<Vec<u32>> {
    kv_blocks.host.recycle_many(table.into_slots());
    for (chain, slot) in chains.iter().zip(slots) {
        match kv_blocks.kv.rebind(*chain, *slot) {
            Ok(()) => {}
            // 回灌 I/O 期间树条目被并发淘汰：**内容已经在设备槽里**，
            // 只是不能再挂到全局内容树。保留槽给本 turn 的会话表用，
            // 不把整条 turn 弃置成 500；下一次同前缀走 fresh/重算。
            Err(StoreError::Unknown(_)) => {
                owl_shared::log_warn!(
                    "store",
                    "回灌落树竞态:块 {chain:?} 已不在树，保留设备槽 {slot} 给本 turn（全局缓存不登记）"
                );
            }
            Err(e) => return Err(e),
        }
    }
    kv_blocks.ops.onloads += chains.len() as u64;
    kv_blocks.ops.onload_bytes += (chains.len() * kv_blocks.slot_bytes()) as u64;
    kv_blocks.ops.onload_batches += 1;
    owl_shared::log_debug!(
        "kv-move",
        "commit-onload n={} slots_free={} host_used={} tree={}",
        chains.len(),
        kv_blocks.slots_free(),
        kv_blocks.host_used_bytes(),
        kv_blocks.kv_stats().cached_blocks
    );
    Ok(slots.to_vec())
}

/// **回灌回滚**(搬运失败后调用;纯 host):槽归还 + 条目删(内容已丢)。
/// 不短路:每条都走完(半删 = 假账);返回第一处错误。
pub fn abort_onload(
    kv_blocks: &mut KvBlockStore,
    chains: &[ChainHash],
    slots: &[u32],
) -> StoreResult<()> {
    let mut first = release_slots(kv_blocks, slots);
    for c in chains {
        let r = kv_blocks.kv.drop_entry(*c).map(|_| ());
        if first.is_ok() {
            first = r;
        }
    }
    first
}

/// 归还一批槽(引用减一;不短路,返回第一处错误)。
fn release_slots(kv_blocks: &mut KvBlockStore, slots: &[u32]) -> StoreResult<()> {
    let mut first = Ok(());
    for s in slots {
        let r = kv_blocks.kv.decref(*s);
        if first.is_ok() {
            first = r;
        }
    }
    first
}

/// 回滚路径收口:回滚成功 ⇒ 上抛原错误;回滚自身失败 ⇒ 响亮记日志,并上抛**回滚错误**
/// (它是账失衡的真不变量,不许被原错误盖掉,也不许只打日志)。
fn finish_rollback(site: &str, primary: StoreError, rollback: StoreResult<()>) -> StoreError {
    match rollback {
        Ok(()) => primary,
        Err(secondary) => {
            owl_shared::log_error!("store", "{site}:回滚失败(原错误:{primary}):{secondary}");
            secondary
        }
    }
}

/// 组换出片:每块 × 每层片段一片
/// (`dev_off = 槽 × 每页字节`;`conn_off` = 该层片段在逻辑块内的起点)。
pub(crate) fn out_pieces(
    kv_blocks: &KvBlockStore,
    planes: &[(ChainHash, u32)],
    plane: usize,
) -> StoreResult<Vec<SwapPiece>> {
    let specs = kv_blocks.pieces_at(plane)?;
    // **平面基址**:第 p 个 rank 的内容落宿主槽的 `p × 单页字节` 起
    // (槽 = world 个平面;漏了这一步 ⇒ peer 覆盖 rank0 的半页)
    let base = plane * kv_blocks.kv.block_bytes();
    let mut out = Vec::with_capacity(planes.len() * specs.len());
    for (k, (_chain, slot)) in planes.iter().enumerate() {
        let mut conn_off = base;
        for p in specs {
            out.push(SwapPiece {
                block: p.buf.id,
                dev_off: *slot as usize * p.stride_bytes,
                conn_off,
                len: p.stride_bytes,
                slot: ConnSlot(k as u64),
            });
            conn_off += p.stride_bytes;
        }
    }
    Ok(out)
}

/// 组换入片(与 [`out_pieces`] 对称;`base_slot` = 台面槽位起点)。
pub(crate) fn in_pieces(
    kv_blocks: &KvBlockStore,
    planes: &[(ChainHash, u32)],
    base_slot: u64,
    plane: usize,
) -> StoreResult<Vec<SwapPiece>> {
    let specs = kv_blocks.pieces_at(plane)?;
    // **平面基址**:第 p 个 rank 的内容落宿主槽的 `p × 单页字节` 起
    // (槽 = world 个平面;漏了这一步 ⇒ peer 覆盖 rank0 的半页)
    let base = plane * kv_blocks.kv.block_bytes();
    let mut out = Vec::with_capacity(planes.len() * specs.len());
    for (k, (_chain, slot)) in planes.iter().enumerate() {
        let mut conn_off = base;
        for p in specs {
            out.push(SwapPiece {
                block: p.buf.id,
                dev_off: *slot as usize * p.stride_bytes,
                conn_off,
                len: p.stride_bytes,
                slot: ConnSlot(base_slot + k as u64),
            });
            conn_off += p.stride_bytes;
        }
    }
    Ok(out)
}

#[allow(dead_code)] // 低层/测试内部 API：公开面收窄后仅内部或诊断路径使用
impl KvBlockStore {
    /// **宿主占位符判定**（`u32::MAX` 哨兵；对象入口）。
    pub fn is_host_placeholder(slot: u32) -> bool {
        is_host_placeholder(slot)
    }

    /// 整链下沉纯计划（不借宿主槽台；begin_offload 才改账）。
    pub fn plan_offload(&self, tail: ChainHash) -> StoreResult<OutPlan> {
        plan_offload(self, tail)
    }

    /// 显式借整链下沉宿主槽台（begin 阶段）。
    pub fn begin_offload_plan(&mut self, plan: &mut OutPlan) -> StoreResult<()> {
        begin_offload(self, plan)
    }

    /// 逐块下沉纯计划。
    pub fn plan_offload_blocks(&self, chains: &[ChainHash]) -> StoreResult<BlockOutPlan> {
        plan_offload_blocks(self, chains)
    }

    /// 显式借逐块下沉宿主槽台。
    pub fn begin_offload_blocks_plan(&mut self, plan: &mut BlockOutPlan) -> StoreResult<()> {
        begin_offload_blocks(self, plan)
    }

    /// 只读拷贝纯计划（设备 → 宿主）。
    pub fn plan_read_blocks(&self, chains: &[ChainHash]) -> StoreResult<ReadPlan> {
        plan_read_blocks(self, chains)
    }

    /// 显式借只读拷贝宿主槽台。
    pub(crate) fn begin_read_blocks_plan(&mut self, plan: &mut ReadPlan) -> StoreResult<()> {
        begin_read_blocks(self, plan)
    }

    /// 归还只读计划的宿主缓冲。
    pub fn recycle_read_plan(&mut self, table: SlotTable) {
        recycle_read_plan(self, table)
    }

    /// 回灌纯计划（宿主 → 设备；不 take/不分配）。
    pub fn plan_onload(&self, chains: &[ChainHash]) -> StoreResult<InPlan> {
        plan_onload(self, chains)
    }

    /// 显式占用宿主内容 + 分配设备槽 + 组片。
    pub fn begin_onload_plan(&mut self, plan: InPlan) -> StoreResult<InPlan> {
        begin_onload(self, plan)
    }

    /// 回灌记账。
    pub fn commit_onload(
        &mut self,
        chains: &[ChainHash],
        slots: &[u32],
        table: SlotTable,
    ) -> StoreResult<Vec<u32>> {
        commit_onload(self, chains, slots, table)
    }

    /// 回灌回滚。
    pub fn abort_onload(&mut self, chains: &[ChainHash], slots: &[u32]) -> StoreResult<()> {
        abort_onload(self, chains, slots)
    }

    /// 换出记账。
    pub fn commit_offload(
        &mut self,
        blocks: &[(ChainHash, u32)],
        table: SlotTable,
    ) -> StoreResult<usize> {
        commit_offload(self, blocks, table)
    }

    /// 换出回滚。
    pub fn abort_offload(&mut self, blocks: &[(ChainHash, u32)]) -> StoreResult<()> {
        abort_offload(self, blocks)
    }

    /// 共享宿主池对 KV 的可用字节。
    pub(crate) fn host_available_bytes(&self) -> StoreResult<usize> {
        Ok(self
            .host_free_slots()?
            .saturating_mul(self.host_slot_bytes()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::utils::id::TOKENS_PER_BLOCK;
    use owl_cpu::CpuFace;
    use owl_iface::contract::Connector;
    use owl_iface::contract::Dtype;
    // 测试编排驱动 CpuFace 需要 trait 方法；生产 store 不依赖 DeviceClient。
    use owl_iface::contract::{DeviceClient, SwapDir, UpStream};

    /// **测试侧编排**(模拟 engine):取计划 → `face.swap` → 回执 → 记账。
    /// 生产里这段编排在 engine(§21);store 侧只出计划与记账 —— 这里替身是为了
    /// 让 store 的搬运闭环仍能在**无 engine** 下测到端到端。
    async fn do_offload(
        kv_blocks: &mut KvBlockStore,
        face: &mut CpuFace,
        tail: ChainHash,
    ) -> StoreResult<usize> {
        let (blocks, pieces, table) = {
            let mut p = plan_offload(kv_blocks, tail)?;
            begin_offload(kv_blocks, &mut p)?;
            (p.blocks, p.pieces, p.table)
        };
        let conn = face
            .swap(SwapDir::Out, &pieces[0], Box::new(table))
            .await
            .map_err(|e| StoreError::Invariant(format!("测试编排 swap(Out) 失败:{e}")))?;
        let table = SlotTable::reclaim(conn)?;
        commit_offload(kv_blocks, &blocks, table)
    }

    /// 同上:回灌一条命令。
    async fn do_onload(
        kv_blocks: &mut KvBlockStore,
        face: &mut CpuFace,
        chains: &[ChainHash],
    ) -> StoreResult<Vec<u32>> {
        let (cs, slots, pieces, table) = {
            let spec = plan_onload(kv_blocks, chains)?;
            let p = begin_onload(kv_blocks, spec)?;
            (p.chains, p.slots, p.pieces, p.table)
        };
        let conn = face
            .swap(SwapDir::In, &pieces[0], Box::new(table))
            .await
            .map_err(|e| StoreError::Invariant(format!("测试编排 swap(In) 失败:{e}")))?;
        let table = SlotTable::reclaim(conn)?;
        commit_onload(kv_blocks, &cs, &slots, table)
    }

    const PIECE_ELEMS: usize = 32; // 128B/片段
    const PAGE_BYTES: usize = PIECE_ELEMS * 4;

    /// 两片段 × `slots` 槽的设备池(CpuFace 真 face)。
    async fn pieces_n(face: &mut CpuFace, slots: usize) -> Vec<PieceSpec> {
        let mut out = Vec::new();
        for _ in 0..2 {
            let b = face
                .alloc(Dtype::F32, PIECE_ELEMS * slots, "t")
                .await
                .expect("池块");
            out.push(PieceSpec {
                buf: b,
                stride_bytes: PAGE_BYTES,
            });
        }
        out
    }

    fn block_store_with(slots: usize) -> KvBlockStore {
        KvBlockStore::open(KvBlockConfig {
            slots,
            block_tokens: TOKENS_PER_BLOCK,
            block_bytes: PIECE_ELEMS * 4 * 2, // 两片段合计 = 一个逻辑块
            cache: CachePolicy::Cap(4 + slots),
            host_bytes: 1 << 20,
            class: BlockClass::KvPage,
            label: "test",
        })
        .expect("构造块账房")
    }

    fn kv_blocks() -> KvBlockStore {
        block_store_with(2)
    }

    /// 往"槽 slot 的每个片段"写可辨识图样。
    ///
    /// 这是**测试编排**（模拟 engine 的 I/O 执行面）；生产 store 不认 `DeviceClient`。
    async fn seed_slot(face: &mut CpuFace, pieces: &[PieceSpec], slot: u32, seed: u8) {
        for p in pieces {
            let pat: Vec<u8> = (0..p.stride_bytes)
                .map(|i| seed.wrapping_add(i as u8))
                .collect();
            let off = slot as usize * p.stride_bytes;
            let mut lease = face
                .alloc_pinned(pat.len(), "store:test-seed")
                .await
                .expect("pinned 暂存");
            lease.slice_bytes_mut()[..pat.len()].copy_from_slice(&pat);
            face.upload_pinned_on(UpStream::Compute, lease, &p.buf, off, pat.len())
                .await
                .expect("seed 写");
        }
        face.sync().await.expect("sync");
    }

    /// 读"槽 slot 的每个片段"（测试编排；见 [`seed_slot`]）。
    async fn read_slot(face: &mut CpuFace, pieces: &[PieceSpec], slot: u32) -> Vec<u8> {
        let mut out = Vec::new();
        for p in pieces {
            let mut dst = vec![0u8; p.stride_bytes];
            face.dtoh_at(&p.buf, slot as usize * p.stride_bytes, &mut dst)
                .await
                .expect("读");
            out.extend_from_slice(&dst);
        }
        out
    }

    #[test]
    fn geometry_is_checked_loudly() {
        // slots = 0 = 未启用账房(合法);误用 = 池耗尽响亮拒
        let mut off = KvBlockStore::open(KvBlockConfig {
            slots: 0,
            block_tokens: 32,
            block_bytes: 1,
            cache: CachePolicy::Cap(0),
            host_bytes: 0,
            class: BlockClass::KvPage,
            label: "off",
        })
        .expect("未启用账房可开");
        let mut t = Vec::new();
        assert!(
            matches!(
                off.ensure_for_len(&mut t, 32),
                Err(StoreError::Exhausted(_))
            ),
            "零槽账房误用必须响亮拒"
        );
        let mut l = kv_blocks();
        let bad = PoolLayout {
            class: BlockClass::KvPage,
            epoch: 1,
            pieces: vec![],
        };
        assert!(l.attach_pool(bad).is_err(), "空布局(0 字节)必须拒");
        assert!(l.layout_epoch().is_none());
    }

    #[tokio::test]
    async fn offload_then_onload_roundtrip_is_byte_exact() {
        let mut face = CpuFace::default();
        let pieces = pieces_n(&mut face, 2).await;
        let mut l = kv_blocks();
        assert_eq!(
            l.attach_pool(PoolLayout {
                class: BlockClass::KvPage,
                epoch: 7,
                pieces: pieces.clone()
            })
            .expect("注册"),
            7
        );
        assert_eq!(l.layout_epoch(), Some(7));

        // 建一条链(两页 ⇒ 槽 0/1),登记缓存后释放会话引用 ⇒ 缓存独占(可换出)
        let tokens: Vec<u32> = (0..64).collect();
        let mut table = Vec::new();
        l.ensure_for_len(&mut table, 64).expect("块表");
        l.register_chain(&tokens, &table).expect("登记");
        let hit = l.match_prefix(&tokens).expect("命中");
        assert_eq!(
            (hit.matched_blocks, hit.slots.len(), hit.hashes.len()),
            (2, 2, 2)
        );
        let tail = hit.hashes[1];
        let tail_slot = hit.slots[1].expect("尾块在设备上");
        l.release_table(&mut table).expect("会话归还");
        assert_eq!(l.report().slots_free, 0, "两页都被缓存持着(缓存独占)");

        // 种图样(直接写设备),再换出
        seed_slot(&mut face, &pieces, tail_slot, 0x40).await;
        let before = read_slot(&mut face, &pieces, tail_slot).await;
        let free_before = l.report().slots_free;
        do_offload(&mut l, &mut face, tail).await.expect("换出");
        let rep = l.report();
        // 新 API 是**链级**下沉(§14.6):tail 一站 ⇒ 整条链(2 块 = 4 片段)全部进宿主。
        assert_eq!(real(rep.host_bytes), PAGE_BYTES * 4, "宿主应持整条链(2 块)");
        assert_eq!(rep.slots_free, free_before + 2, "摘绑定 ⇒ 两槽回池");
        assert_eq!(
            l.carrier_of(tail).expect("在账"),
            Carrier::Host,
            "载体 = 宿主"
        );
        // S3-3b:宿主格命中**不再整条拒** —— 命中面逐块给出载体,engine 段边界回灌
        let h2 = l.match_prefix(&tokens).expect("宿主格也可命中");
        assert_eq!(h2.matched_blocks, 2, "内容仍在(只是载体在宿主)");
        assert_eq!(h2.slots[1], None, "尾块在宿主层");
        assert!(!h2.all_resident(), "整条未全驻留");
        assert_eq!(
            h2.pending_host(),
            vec![hit.hashes[0], tail],
            "整条链待回灌(链头段在内)"
        );

        // 换回:整条链回到设备(host 只留 0)
        let back = do_onload(&mut l, &mut face, &h2.pending_host())
            .await
            .expect("换回");
        assert_eq!(back.len(), 2, "整条回灌");
        let slot2 = back[1];
        assert_eq!(l.carrier_of(tail).expect("在账"), Carrier::Device(slot2));
        assert_eq!(real(l.report().host_bytes), 0, "宿主缓冲已回收");
        let after = read_slot(&mut face, &pieces, slot2).await;
        assert_eq!(after, before, "换出→换回必须逐字节一致");
    }

    /// **宿主副本已丢时，drop 仍必须把树条目一起摘掉**（2026-12-03）。
    ///
    /// 旧实现 `host.evict(chain)?` 在副本缺失时提前返回，树条目留在 Host 层；
    /// 下一次 `store_load` 走到“回灌前置”才炸 500。这里锁住幂等收口。
    #[test]
    fn drop_cached_missing_host_still_closes_tree_entry() {
        let mut l = block_store_with(2);
        let block_bytes = PIECE_ELEMS * 4 * 2;
        let tokens: Vec<u32> = (0..TOKENS_PER_BLOCK as u32).collect();
        let mut table = Vec::new();
        l.ensure_for_len(&mut table, tokens.len()).expect("块表");
        l.register_chain(&tokens, &table).expect("登记");
        let tail = l.match_prefix(&tokens).expect("命中").hashes[0];
        l.release_table(&mut table).expect("归还");
        l.put_host(
            tail,
            crate::tier::host::HostBlock::from_bytes(vec![9u8; block_bytes]),
        )
        .expect("入宿主");
        let _ = l.host_take(tail).expect("模拟宿主副本丢失");
        let before = l.host_drop_missing();
        l.drop_cached(tail).expect("副本缺失也必须幂等收口");
        assert!(
            l.carrier_of(tail).is_err(),
            "树条目必须一起摘掉，不能留 Host 幽灵"
        );
        assert_eq!(l.host_drop_missing(), before + 1, "缺失计数必须可见");
    }

    /// **宿主满时只把真有宿主副本的块交给溢写面**（2026-12-03）。
    ///
    /// 树里 `slot=None` 有两种载体：Host（有 RAM 副本）和 Disk（内容只在盘上）。
    /// 候选若把 Disk-only 也交出去，`host_take` 会 `Unknown`，溢写面空转；
    /// 本门锁住“候选 ⊆ 真宿主”，并验证 protect / limit 零副作用。
    #[test]
    fn host_spill_candidates_exclude_disk_only_and_protected() {
        let mut l = block_store_with(4);
        let block_bytes = PIECE_ELEMS * 4 * 2;

        // a: 真宿主副本
        let a_tokens: Vec<u32> = (0..TOKENS_PER_BLOCK as u32).collect();
        let mut ta = Vec::new();
        l.ensure_for_len(&mut ta, a_tokens.len()).expect("a 块表");
        l.register_chain(&a_tokens, &ta).expect("a 登记");
        let a = l.match_prefix(&a_tokens).expect("a 命中").hashes[0];
        l.release_table(&mut ta).expect("a 归还");
        l.put_host(
            a,
            crate::tier::host::HostBlock::from_bytes(vec![1u8; block_bytes]),
        )
        .expect("a 入宿主");

        // b: 树里有条目、slot=None，但没有宿主副本（盘上-only 的形态）
        let b_tokens: Vec<u32> = (1000..1000 + TOKENS_PER_BLOCK as u32).collect();
        l.register_chain_offloaded(&b_tokens)
            .expect("b 盘上重建式登记");

        let c = l.host_spill_candidates(&[], 8);
        assert_eq!(c, vec![a], "只出真宿主块，不出 disk-only");
        assert!(
            l.host_spill_candidates(&[a], 8).is_empty(),
            "保护块不得成为溢写候选"
        );
        assert!(
            l.host_spill_candidates(&[], 0).is_empty(),
            "limit=0 必须零候选"
        );
        assert!(l.host_contains(a), "查询不得移动内容");
    }

    /// **宿主削减不得把 disk-only 当宿主**（2026-12-03 现场回归）。
    ///
    /// `slot=None` 只说明不在设备；盘上-only 的条目没有宿主副本。
    /// 旧 `host_prune_candidates` 只过滤 `slot=None`，会把盘上-only 的叶
    /// 交给 `host_relieve` ⇒ 摘树留孤盘、链尾缩水。这里锁住只出真宿主块。
    #[test]
    fn host_prune_candidates_exclude_disk_only() {
        let mut l = block_store_with(2);
        let block_bytes = PIECE_ELEMS * 4 * 2;
        let ta: Vec<u32> = (0..TOKENS_PER_BLOCK as u32).collect();
        let tb: Vec<u32> = (1000..1000 + TOKENS_PER_BLOCK as u32).collect();
        let mut ta_tbl = Vec::new();
        l.ensure_for_len(&mut ta_tbl, ta.len()).expect("A 块表");
        l.register_chain(&ta, &ta_tbl).expect("A 登记");
        l.release_table(&mut ta_tbl).expect("A 归还");
        let a = l.match_prefix(&ta).expect("A 命中").hashes[0];
        l.put_host(
            a,
            crate::tier::host::HostBlock::from_bytes(vec![1u8; block_bytes]),
        )
        .expect("A 入宿主");

        // B 只有树条目、没有宿主副本（模拟盘上-only）。
        let mut tb_tbl = Vec::new();
        l.ensure_for_len(&mut tb_tbl, tb.len()).expect("B 块表");
        l.register_chain(&tb, &tb_tbl).expect("B 登记");
        l.release_table(&mut tb_tbl).expect("B 归还");
        let b = l.match_prefix(&tb).expect("B 命中").hashes[0];
        assert!(!l.host_contains(b));

        let victims = l.host_prune_candidates(&[], 8);
        assert!(victims.contains(&a), "真宿主块应可削：{victims:?}");
        assert!(
            !victims.contains(&b),
            "disk-only 不得进宿主削减面：{victims:?}"
        );
    }

    /// **部分下沉的链必须是宿主可削面**（2026-12-03 fork 用例 500 回归）。
    ///
    /// 现场：宿主 3.96 GiB 满，树里能削的全是"尾在宿主、前缀还在设备"的
    /// 部分链；旧实现要求整链在宿主 ⇒ 候选 0 ⇒ `host.land` 硬报
    /// `共享宿主层越界`（整个 turn 500）。半链削尾只动宿主副本，设备前缀
    /// 不受影响，所以必须可削。
    #[test]
    fn partial_host_chain_is_prunable_for_host_relief() {
        let mut l = block_store_with(4);
        let block_bytes = PIECE_ELEMS * 4 * 2;
        let toks: Vec<u32> = (0..(3 * TOKENS_PER_BLOCK as u32)).collect();
        let mut table = Vec::new();
        l.ensure_for_len(&mut table, toks.len()).expect("块表");
        l.register_chain(&toks, &table).expect("登记");
        l.release_table(&mut table).expect("归还");
        let tail = l.match_prefix(&toks).expect("命中").hashes[2];
        let chain = l.chain_blocks(tail);
        l.put_host(
            chain[2],
            crate::tier::host::HostBlock::from_bytes(vec![9u8; block_bytes]),
        )
        .expect("尾块入宿主");
        assert!(l.chain_dev_span(tail).is_some(), "设备前缀仍在");

        let victims = l.host_prune_candidates(&[], 4);
        assert_eq!(
            victims,
            vec![chain[2]],
            "部分链的宿主尾必须可削:{victims:?}"
        );
        l.drop_cached(chain[2]).expect("削宿主尾");
        assert!(
            l.match_prefix(&toks).expect("前缀仍在").matched_blocks >= 2,
            "设备前缀不得被牵连"
        );
    }

    /// **W2 回归门**：分离式下沉的**在飞借台**也要算进宿主预算。
    ///
    /// 现场(2026-10-28, 255k 会话第 2 轮追加)：宿主 10 GiB 被别的会话 + 在飞
    /// 批次占满 ⇒ `land` 报「宿主层越界 …（需先驱逐）」而整发 500。
    /// 判据：`plan` 借台时 `acquire` 看不见在飞块（既不在 resident 也不在 free），
    /// 于是「4 槽预算、3 块常驻、再沉 2 块」能一路放行到落地——落地必须**先驱逐**
    /// 再落，而不是拒。
    #[tokio::test]
    async fn commit_offload_evicts_when_inflight_borrow_covers_the_gap() {
        let mut face = CpuFace::default();
        let pieces = pieces_n(&mut face, 8).await;
        let block_bytes = PIECE_ELEMS * 4 * 2;
        // 宿主只容 4 块:先塞满 3 块,再沉一条 2 块的链(旧账必越界)
        let mut l = KvBlockStore::open(KvBlockConfig {
            slots: 8,
            block_tokens: TOKENS_PER_BLOCK,
            block_bytes,
            cache: CachePolicy::Cap(16),
            host_bytes: 4 * block_bytes,
            class: BlockClass::KvPage,
            label: "host-4",
        })
        .expect("构造块账房");
        l.attach_pool(PoolLayout {
            class: BlockClass::KvPage,
            epoch: 1,
            pieces: pieces.clone(),
        })
        .expect("注册布局");

        // 三条单块链 → 各沉一块(占 3 个宿主槽)
        for i in 0..3u32 {
            let tokens: Vec<u32> = (i * 64..i * 64 + TOKENS_PER_BLOCK as u32).collect();
            let mut table = Vec::new();
            l.ensure_for_len(&mut table, TOKENS_PER_BLOCK)
                .expect("块表");
            l.register_chain(&tokens, &table).expect("登记");
            let hit = l.match_prefix(&tokens).expect("命中");
            let tail = *hit.hashes.last().expect("尾块");
            l.release_table(&mut table).expect("会话归还");
            do_offload(&mut l, &mut face, tail).await.expect("单块下沉");
        }
        assert_eq!(
            l.host_free_slots().expect("宿主空闲"),
            1,
            "宿主: 4 槽 − 3 块驻留"
        );

        // 第四条链 = 2 块:借台时账上看不出在飞 ⇒ 两槽都能借到
        let tokens: Vec<u32> = (1000..1000 + 2 * TOKENS_PER_BLOCK as u32).collect();
        let mut table = Vec::new();
        l.ensure_for_len(&mut table, 2 * TOKENS_PER_BLOCK)
            .expect("块表");
        l.register_chain(&tokens, &table).expect("登记");
        let hit = l.match_prefix(&tokens).expect("命中");
        let tail = *hit.hashes.last().expect("尾块");
        l.release_table(&mut table).expect("会话归还");

        // ① **计划面就该拒**:借到第 2 块时"在飞借台 1 块"必须计入预算
        //    (旧账看不见它 ⇒ 一路放行,直到 land 才以「需先驱逐」整发 500)
        let mut inflight = plan_offload(&l, tail).expect("纯计划可出片");
        let err = match begin_offload(&mut l, &mut inflight) {
            Ok(()) => panic!("在飞借台必须计入预算(旧账放行 = land 才炸)"),
            Err(e) => e,
        };
        assert!(
            matches!(err, StoreError::Exhausted(_)),
            "必须是预算不足(不是别的错): {err:?}"
        );
        // ② 按既有政策让位(与 `plan_kv_offload` 同一口)后重试 ⇒ 落地
        let before = l.host_relief_blocks();
        assert_eq!(l.host_relieve(1, &[]).expect("让位"), 1, "逐掉 1 块最冷");
        let n = do_offload(&mut l, &mut face, tail)
            .await
            .expect("让位后必须能落,不许拒");
        assert_eq!(n, 2, "两块的链整条落宿主");
        assert!(l.host_relief_blocks() > before, "让位可观测");
        assert!(
            real(l.report().host_bytes) <= 4 * block_bytes,
            "宿主物理占用 {} ≤ 预算 {}",
            real(l.report().host_bytes),
            4 * block_bytes
        );
    }

    /// **只读出片 ≠ 下沉票**（S6.2 checkpoint 的核心语义差异）。
    ///
    /// 下沉票对 `refs == 2`（会话持有 = **活跃块**）记 `LiveRefs` 跳过 ——
    /// 而 checkpoint 的对象**正是**活跃块。本门钉住：
    /// ① `plan_read_blocks` 对活跃块**出票**；② 不碰账（块仍绑设备槽、
    /// refs 不变）；③ 缓冲可归还（复制语义不留故障）。
    #[tokio::test]
    async fn plan_read_blocks_reads_live_blocks_without_touching_ledger() {
        let mut face = CpuFace::default();
        let pieces = pieces_n(&mut face, 2).await;
        let mut l = kv_blocks();
        l.attach_pool(PoolLayout {
            class: BlockClass::KvPage,
            epoch: 1,
            pieces: pieces.clone(),
        })
        .expect("注册布局");

        let tokens: Vec<u32> = (0..64).collect();
        let mut table = Vec::new();
        l.ensure_for_len(&mut table, 64).expect("块表");
        l.register_chain(&tokens, &table).expect("登记");
        // ⚠️ **不** release_table ⇒ 会话仍持有 ⇒ refs == 2（活跃块）
        let hit = l.match_prefix(&tokens).expect("命中");
        let (h0, s0) = (hit.hashes[0], hit.slots[0].expect("设备块"));
        assert_eq!(l.slot_refs(s0), 2, "活跃块 refs 必须 == 2");

        // ① 下沉票在这一刻会拒（LiveRefs），只读票必须出
        let off = plan_offload_blocks(&l, &[h0]).expect("下沉计划");
        assert!(off.is_empty(), "下沉票必须跳过活跃块: {:?}", off.skipped);
        assert_eq!(off.skipped[0].1, SkipWhy::LiveRefs);
        let mut p = plan_read_blocks(&l, &[h0]).expect("只读出片");
        begin_read_blocks(&mut l, &mut p).expect("借只读槽台");
        assert_eq!(p.len(), 1, "只读票必须**不**看 refs");
        assert_eq!(p.chains, vec![h0]);

        // ② 账不变：仍绑原设备槽、refs 不变、宿主无新驻留
        assert_eq!(l.carrier_of(h0).expect("在账"), Carrier::Device(s0));
        assert_eq!(l.slot_refs(s0), 2, "只读不得改引用账");
        let host_before = l.report().host_bytes;

        // ③ 内容真的搬到了槽台（swap 后逐槽可读），结束后归还缓冲
        let conn = face
            .swap(SwapDir::Out, &p.pieces[0], Box::new(p.table))
            .await
            .expect("swap(Out)");
        let tbl = SlotTable::reclaim(conn).expect("取台");
        let slot_bytes = l.host_slot_bytes();
        let mut buf = vec![0u8; slot_bytes];
        tbl.get(ConnSlot(0), 0, &mut buf).expect("读槽 0");
        assert_eq!(buf.len(), slot_bytes);
        recycle_read_plan(&mut l, tbl);

        assert_eq!(
            real(l.report().host_bytes),
            host_before,
            "归还后宿主字节回到基线"
        );
        assert_eq!(
            l.carrier_of(h0).expect("在账"),
            Carrier::Device(s0),
            "块仍在设备"
        );
    }

    #[tokio::test]
    async fn offload_is_rejected_when_a_session_holds_or_host_is_off() {
        let mut face = CpuFace::default();
        let pieces = pieces_n(&mut face, 2).await;
        // ① 宿主层关闭(host_bytes = 0)= 默认档:第一枪响亮拒
        let mut closed = KvBlockStore::open(KvBlockConfig {
            slots: 2,
            block_tokens: TOKENS_PER_BLOCK,
            block_bytes: PIECE_ELEMS * 4 * 2,
            cache: CachePolicy::Cap(4),
            host_bytes: 0,
            class: BlockClass::KvPage,
            label: "closed",
        })
        .expect("构造块账房");
        closed
            .attach_pool(PoolLayout {
                class: BlockClass::KvPage,
                epoch: 1,
                pieces: pieces.clone(),
            })
            .expect("注册");
        let tokens: Vec<u32> = (0..32).collect();
        let mut table = Vec::new();
        closed.ensure_for_len(&mut table, 32).expect("块表");
        closed.register_chain(&tokens, &table).expect("登记");
        let tail = closed.match_prefix(&tokens).expect("命中").hashes[0];
        closed.release_table(&mut table).expect("归还");
        let err = do_offload(&mut closed, &mut face, tail)
            .await
            .expect_err("关层必拒");
        assert!(matches!(err, StoreError::Exhausted(_)), "得 {err:?}");

        // ② 会话仍持引用 ⇒ 活跃面不可下沉
        let mut l = kv_blocks();
        l.attach_pool(PoolLayout {
            class: BlockClass::KvPage,
            epoch: 1,
            pieces: pieces.clone(),
        })
        .expect("注册");
        let mut t2 = Vec::new();
        l.ensure_for_len(&mut t2, 32).expect("块表");
        l.register_chain(&tokens, &t2).expect("登记");
        let c2 = l.match_prefix(&tokens).expect("命中").hashes[0];
        let err = do_offload(&mut l, &mut face, c2)
            .await
            .expect_err("活跃面必拒");
        assert!(
            matches!(err, StoreError::Busy(_)),
            "活跃面拒 = Busy(调用方据此跳过候选),得 {err:?}"
        );
    }

    /// **§14.6 链级卸载**:一条链(尾 → 头)一次搬完 —— 链头段也在宿主,
    /// 下次同前缀命中**从链头就是宿主格**(`pending > 0` ⇒ 回灌真会触发)。
    #[tokio::test]
    async fn offload_chain_moves_the_whole_chain_tail_to_head() {
        let mut face = CpuFace::default();
        let pieces = pieces_n(&mut face, 3).await;
        let mut l = block_store_with(3);
        l.attach_pool(PoolLayout {
            class: BlockClass::KvPage,
            epoch: 1,
            pieces: pieces.clone(),
        })
        .expect("注册");

        // 三块链(96 token);登记后会话归还 ⇒ 缓存独占
        let tokens: Vec<u32> = (0..96).collect();
        let mut table = Vec::new();
        l.ensure_for_len(&mut table, 96).expect("块表");
        l.register_chain(&tokens, &table).expect("登记");
        let hit = l.match_prefix(&tokens).expect("命中");
        assert_eq!(hit.matched_blocks, 3);
        let (head, tail) = (hit.hashes[0], hit.hashes[2]);
        l.release_table(&mut table).expect("会话归还");

        // 种可辨识图样,记下每块内容(逻辑序)
        let mut before = Vec::new();
        for (i, s) in hit.slots.iter().enumerate() {
            let slot = s.expect("设备上");
            seed_slot(&mut face, &pieces, slot, 0x10 * (i as u8 + 1)).await;
            before.push(read_slot(&mut face, &pieces, slot).await);
        }

        // 候选:整条链一张票(dev_blocks = 3)
        let cands = l.chain_offload_candidates(&[], 1);
        assert_eq!(cands.len(), 1, "只有一条链:{cands:?}");
        assert_eq!(cands[0].tail, tail);
        assert_eq!(cands[0].head, head);
        assert_eq!((cands[0].dev_blocks, cands[0].blocks), (3, 3));

        // 整条搬:链头段也必须到宿主(§14.6 律 1:半截链 = 碎片)
        let moved = do_offload(&mut l, &mut face, tail).await.expect("整条下沉");
        assert_eq!(moved, 3);
        for (i, h) in hit.hashes.iter().enumerate() {
            assert_eq!(
                l.carrier_of(*h).expect("在账"),
                Carrier::Host,
                "第 {i} 块应在宿主"
            );
        }
        assert_eq!(l.report().slots_free, 3, "三块设备槽全回池");

        // 命中面:三格全 host ⇒ 三块待回灌(engine 在段边界逐块回灌)
        let h2 = l.match_prefix(&tokens).expect("宿主格仍命中");
        assert_eq!(h2.matched_blocks, 3);
        assert_eq!(h2.pending_host().len(), 3, "真源:待回灌清单非空");
        assert!(!h2.all_resident());

        // 整条再搬一次:幂等(全在宿主 ⇒ 无槽可腾 ⇒ 响亮拒,零副作用)
        let err = do_offload(&mut l, &mut face, tail)
            .await
            .expect_err("空票必拒");
        assert!(matches!(err, StoreError::Busy(_)), "得 {err:?}");

        // 回灌:逐字节复原(逻辑序)
        for (i, h) in h2.hashes.iter().enumerate() {
            let slot = do_onload(&mut l, &mut face, &[*h]).await.expect("回灌")[0];
            assert_eq!(
                read_slot(&mut face, &pieces, slot).await,
                before[i],
                "块 {i} 逐字节一致"
            );
        }
        assert_eq!(l.report().host_blocks, 0, "宿主副本已全部移出");
    }

    /// **批量回灌(§15 批面)**:一条 swap 搬 N 块 —— 同序新槽、逐字节复原、
    /// **命令计数 = 1**(块计数 = N);空表 = 空结果(不触命令)。
    #[tokio::test]
    async fn onload_blocks_moves_n_blocks_in_one_command() {
        let mut face = CpuFace::default();
        let pieces = pieces_n(&mut face, 3).await;
        let mut l = block_store_with(3);
        l.attach_pool(PoolLayout {
            class: BlockClass::KvPage,
            epoch: 1,
            pieces: pieces.clone(),
        })
        .expect("注册");

        // 两块的链;登记后归还 ⇒ 缓存独占
        let tokens: Vec<u32> = (0..64).collect();
        let mut table = Vec::new();
        l.ensure_for_len(&mut table, 64).expect("块表");
        l.register_chain(&tokens, &table).expect("登记");
        let hit = l.match_prefix(&tokens).expect("命中");
        let hashes = hit.hashes.clone();
        l.release_table(&mut table).expect("会话归还");

        // 种图样(逐块可辨识)后整条沉宿主
        let mut before = Vec::new();
        for (i, s) in hit.slots.iter().enumerate() {
            let slot = s.expect("设备上");
            seed_slot(&mut face, &pieces, slot, 0x20 * (i as u8 + 1)).await;
            before.push(read_slot(&mut face, &pieces, slot).await);
        }
        let tail = *hashes.last().expect("尾块");
        assert_eq!(
            do_offload(&mut l, &mut face, tail).await.expect("整条沉"),
            2
        );
        let ops0 = l.report().ops;
        assert_eq!(
            (ops0.offload_batches, ops0.offloads),
            (1, 2),
            "换出:1 命令 2 块"
        );

        // 批量回灌:**一条命令**
        let slots = do_onload(&mut l, &mut face, &hashes)
            .await
            .expect("批量回灌");
        assert_eq!(slots.len(), 2, "同序返回两个槽");
        let ops1 = l.report().ops;
        assert_eq!(
            (ops1.onload_batches, ops1.onloads),
            (1, 2),
            "回灌:1 命令 2 块"
        );
        for (i, slot) in slots.iter().enumerate() {
            assert_eq!(
                read_slot(&mut face, &pieces, *slot).await,
                before[i],
                "块 {i} 逐字节一致"
            );
        }
        assert_eq!(l.report().host_blocks, 0, "宿主副本已全部取出");
        // 空表 = 空结果(不触命令、不报错 —— 调用方的"无待回灌"路径)
        assert!(do_onload(&mut l, &mut face, &[])
            .await
            .expect("空表")
            .is_empty());
    }

    /// 活跃面(会话持有整条链)⇒ 链级候选不出票、整条搬**零副作用**拒。
    #[tokio::test]
    async fn chain_offload_refuses_while_a_session_holds() {
        let mut face = CpuFace::default();
        let pieces = pieces_n(&mut face, 2).await;
        let mut l = kv_blocks();
        l.attach_pool(PoolLayout {
            class: BlockClass::KvPage,
            epoch: 1,
            pieces,
        })
        .expect("注册");
        let tokens: Vec<u32> = (0..64).collect();
        let mut table = Vec::new();
        l.ensure_for_len(&mut table, 64).expect("块表");
        l.register_chain(&tokens, &table).expect("登记");
        let tail = l.match_prefix(&tokens).expect("命中").hashes[1];
        // 会话仍持引用
        assert!(
            l.chain_offload_candidates(&[], 4).is_empty(),
            "活跃面不得出票"
        );
        let err = do_offload(&mut l, &mut face, tail)
            .await
            .expect_err("活跃面必拒");
        assert!(matches!(err, StoreError::Busy(_)), "得 {err:?}");
        assert_eq!(l.report().host_blocks, 0, "拒 = 零副作用(不许搬半截)");
        assert_eq!(l.report().ops.offloads, 0);
        l.release_table(&mut table).expect("收拾");
    }

    /// 关宿主层时:显式逐缓存仍走纯设备路径（Phase 2 后 `ensure_for_len` 只纯分配）。
    #[test]
    fn pressure_without_host_never_touches_host_tier() {
        let mut l = KvBlockStore::open(KvBlockConfig {
            slots: 2,
            block_tokens: TOKENS_PER_BLOCK,
            block_bytes: 1 << 20,
            cache: CachePolicy::Cap(2),
            host_bytes: 0,
            class: BlockClass::KvPage,
            label: "no-host",
        })
        .expect("构造块账房");
        let mut t = Vec::new();
        l.ensure_for_len(&mut t, 32).expect("块表");
        l.register_chain(&(0..32u32).collect::<Vec<_>>(), &t)
            .expect("登记");
        l.release_table(&mut t).expect("归还");
        l.kv.evict_cached(1).expect("显式逐一槽");
        let mut t2 = Vec::new();
        l.ensure_for_len(&mut t2, 64).expect("纯分配放行");
        let rep = l.report();
        assert_eq!(rep.host_bytes, 0, "关宿主层:压力驱逐不得碰宿主");
        assert_eq!(rep.ops.offloads, 0);
    }

    /// **同病第二扇门（2026-10-24）**：启动按盘上索引重建树走
    /// `register_chain_offloaded`，超缓存上限会逐出旧条目；被逐条目若载体在
    /// 宿主，宿主副本必须一起丢 —— 否则留尸（与 `register_chain_owned` 那次
    /// 是同一种毒：树账与宿主账对不上 ⇒ 日后同身份 `host.land` 必撞）。
    #[test]
    fn offloaded_rebuild_drops_host_copies_of_evicted() {
        let mut l = block_store_with(2); // cache cap = 4 + 2 = 6 块
        let block_bytes = PIECE_ELEMS * 4 * 2;

        // ① 一块真内容沉到宿主（树 slot=None + 宿主有副本）
        let a_tokens: Vec<u32> = (0..TOKENS_PER_BLOCK as u32).collect();
        let mut table = Vec::new();
        l.ensure_for_len(&mut table, a_tokens.len()).expect("块表");
        l.register_chain(&a_tokens, &table).expect("登记");
        let a = l.match_prefix(&a_tokens).expect("命中").hashes[0];
        l.release_table(&mut table).expect("归还");
        l.put_host(
            a,
            crate::tier::host::HostBlock::from_bytes(vec![7u8; block_bytes]),
        )
        .expect("入宿主");
        assert!(l.host_contains(a), "前置：宿主确有副本");

        // ② 按盘重建式登记（无设备槽），超上限 ⇒ 最冷的 a 被逐出树
        for i in 0..6u32 {
            let t: Vec<u32> = (100 + i * 32..100 + i * 32 + TOKENS_PER_BLOCK as u32).collect();
            l.register_chain_offloaded(&t).expect("盘索重建式登记");
        }
        assert!(!l.host_contains(a), "被逐条目的宿主副本不得留尸");
        assert_eq!(l.host_duplicate_landings(), 0, "全程不该出现同身份重复落地");
    }

    /// **2026-10-25 粘性毒化回归**:回灌计划在**槽不足**时失败,已取出的宿主内容
    /// 必须原样放回(旧版 `recycle_many` 丢掉内容 ⇒ 树说宿主、宿主无副本 ⇒
    /// 后续任何 drop 都撞 `Unknown`,每个 turn 全灭)。
    /// 回滚契约(2026-12-03 review):任一步失败不许短路(首错之后的合法槽照还),
    /// 且上抛**第一处**错误。
    #[tokio::test]
    async fn abort_onload_keeps_going_after_first_error() {
        let mut face = CpuFace::default();
        let pieces = pieces_n(&mut face, 2).await;
        let mut l = kv_blocks(); // 2 槽
        l.attach_pool(PoolLayout {
            class: BlockClass::KvPage,
            epoch: 1,
            pieces,
        })
        .expect("注册");
        let good = l.kv.alloc_slot().expect("槽");
        assert_eq!(l.report().slots_free, 1, "前置:一槽已占");
        // 999 越界 ⇒ 首错;good 必须仍被归还。
        let err = abort_onload(&mut l, &[], &[999, good]).expect_err("越界槽必须报错");
        assert!(matches!(err, StoreError::Invariant(_)), "得 {err:?}");
        assert_eq!(l.report().slots_free, 2, "首错之后的合法槽仍必须归还");
    }

    #[tokio::test]
    async fn plan_onload_slot_exhaustion_keeps_host_content() {
        let mut face = CpuFace::default();
        let pieces = pieces_n(&mut face, 2).await;
        let mut l = kv_blocks(); // 2 槽
        l.attach_pool(PoolLayout {
            class: BlockClass::KvPage,
            epoch: 1,
            pieces,
        })
        .expect("注册");

        // A:一块;登记缓存后放会话引用 ⇒ 可下沉(腾出 1 槽)。
        let toks_a: Vec<u32> = (0..32).collect();
        let mut ta = Vec::new();
        l.ensure_for_len(&mut ta, 32).expect("A 块表");
        l.register_chain(&toks_a, &ta).expect("A 登记");
        l.release_table(&mut ta).expect("A 会话归还");
        let tail_a = l.match_prefix(&toks_a).expect("A 命中").hashes[0];
        do_offload(&mut l, &mut face, tail_a)
            .await
            .expect("A 整链下沉");
        assert!(l.host_contains(tail_a), "前置:宿主有副本");
        assert_eq!(l.report().slots_free, 2, "A 整链(1 块)下沉后两槽都空");

        // B:两块占满补充后的两槽。
        let toks_b: Vec<u32> = (100..164).collect();
        let mut tb = Vec::new();
        l.ensure_for_len(&mut tb, 64).expect("B 块表");
        l.register_chain(&toks_b, &tb).expect("B 登记");
        l.release_table(&mut tb).expect("B 会话归还");
        assert_eq!(l.report().slots_free, 0, "槽已占满");

        // 回灌失败(无槽)—— 宿主内容不许丢。
        let err = match plan_onload(&l, &[tail_a]) {
            Err(e) => e,
            Ok(_) => panic!("无槽必须拒"),
        };
        assert!(matches!(err, StoreError::Exhausted(_)), "得 {err:?}");
        assert!(l.host_contains(tail_a), "失败回滚后宿主内容必须还在");
        let hit = l.match_prefix(&toks_a).expect("A 仍在树");
        assert!(hit.slots[0].is_none(), "树仍是宿主驻留(slot=None)");
        assert_eq!(l.host_drop_missing(), 0, "不应有账漂");

        // 松开一槽后回灌必须成功(内容一直可用,不是“失败即丢”)。
        let tail_b = l.match_prefix(&toks_b).expect("B 命中").hashes[0];
        l.drop_cached(tail_b).expect("腾一槽");
        let spec = plan_onload(&l, &[tail_a]).expect("有槽后回灌纯计划");
        let p = begin_onload(&mut l, spec).expect("begin 取宿主内容");
        assert!(!l.host_contains(tail_a), "begin 成功 = 内容已交给槽台");
        commit_onload(&mut l, &p.chains, &p.slots, p.table).expect("回灌记账");
        let hit = l.match_prefix(&toks_a).expect("A 命中");
        assert!(hit.slots[0].is_some(), "树已重绑设备槽");
    }

    /// **删除幂等**:树账说宿主、宿主副本已不在(历史内容丢失/账漂)时,
    /// `drop_host_*` 不得上抛 `Unknown` 把后续 turn 全灭;必须计数 + WARN 并继续。
    #[tokio::test]
    async fn missing_host_copy_on_drop_is_idempotent_not_fatal() {
        let mut face = CpuFace::default();
        let pieces = pieces_n(&mut face, 2).await;
        let mut l = kv_blocks();
        l.attach_pool(PoolLayout {
            class: BlockClass::KvPage,
            epoch: 1,
            pieces,
        })
        .expect("注册");
        let toks: Vec<u32> = (0..64).collect();
        let mut t = Vec::new();
        l.ensure_for_len(&mut t, 64).expect("块表");
        l.register_chain(&toks, &t).expect("登记");
        l.release_table(&mut t).expect("会话归还");
        let tail = l.match_prefix(&toks).expect("命中").hashes[1];
        do_offload(&mut l, &mut face, tail).await.expect("下沉");
        assert!(l.host_contains(tail));

        // 模拟历史内容丢失(树未改):宿主副本先没。
        l.host.evict(tail).expect("模拟内容丢失");
        assert!(!l.host_contains(tail));
        l.drop_host_evicted(&[(tail, None)])
            .expect("幂等删除不得上抛");
        l.drop_host_chains(&[tail]).expect("重复幂等删除也不得上抛");
        assert_eq!(l.host_drop_missing(), 2, "两处缺失都要入账(响亮)");
    }

    /// 字节口径直读（测试可读性；`usize` 本身即字节）。
    fn real(v: usize) -> usize {
        v
    }
}


/// **KV 原子 swap 计划**（A 设备 ↔ B 宿主）。
///
/// `out` = A 的设备块与原槽；`incoming` = B 的宿主块与目标槽（复用 A 的槽）。
/// pieces 是 store 描述的 DMA 片；engine 用临时宿主块执行两段 swap，再
/// `commit_swap`。槽引用数不增不减。
#[derive(Clone, Debug, Default)]
pub struct SwapKvPlan {
    /// 换出到宿主的 A 块（原设备槽）。
    pub out: Vec<(ChainHash, u32)>,
    /// 换入到设备的 B 块（目标槽 = 对应 A 的槽）。
    pub incoming: Vec<(ChainHash, u32)>,
    /// A 设备 → 临时宿主，每平面一组片。
    pub out_pieces: Vec<Vec<SwapPiece>>,
    /// B 宿主 → A 设备槽，每平面一组片。
    pub in_pieces: Vec<Vec<SwapPiece>>,
}
