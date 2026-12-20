//! 客户端 Session:agent 连续会话(应用层词汇;2026-09-26 用户裁定)。
//!
//! # 三层词汇(引擎侧权威定义)
//!
//! - **Session(本模块)**:一个 agent 的**连续会话**(多轮 prompt)。
//!   引擎侧的感知形态 = **KV cache 区域 + 会话 token 账**:客户端每轮
//!   发全量 prompt,引擎对已缓存前缀**不重算**(增量 prefill 只喂新增
//!   token)—— 这就是"引擎感知 session"的全部含义;
//! - **Turn**(turn.rs):用户发来一条新消息(全量 prompt)→ 一个推理
//!   生命周期(提交 → 推理 → 产出文本/工具调用);
//! - **Step**:turn 内一次**推理段** —— 模型推理出工具调用 → 客户端
//!   执行工具 → 结果回传 → 继续推理 = 下一个 step。step 的 prompt 段
//!   内部再走 chunked prefill(块循环)。
//!
//! 层级:Session ⊃ Turn ⊃ Step。图捕获/回放的底层概念(GraphPlan)与
//! 本模块无关。
//!
//! **2026-11-15 自 `owl-engine::serve::session` 下沉到 `owl-store`**：
//! KV/快照/准入的容量决策需要直接看到会话账（`tokens` / 链 / 快照资产），
//! 会话账因此与 `StoreCore`/`KvBlockStore`/`StateStore` 同屋；engine 侧保留
//! `crate::session` 路径兼容。
//!
//! **2026-11-16 语义收口**：历史长度只有一个真源 = `tokens.len()`；
//! 不再维护第二份 `cached_len`。设备表覆盖的前缀属于 turn 执行态
//! (`ActiveTurn.cached_start` / `BeginPlan`)，由调度面持有；会话账只记历史。
//!
//! # M0.5 形态
//!
//! 单槽串行:同一时刻一个活跃 session 独占 KV 槽区(0 号区起);
//! `tokens` 记录会话历史，**历史长度唯一真源 = `tokens.len()`**；
//! 实际可复用面由 store 内容树/快照回答，不再维护第二份 `cached_len`。
//!
//! **S0 接线(2026-09-26)**:SessionTable 已入 Engine —— 同会话
//! turn 开启时跳过 GDN 重置;`submit(None)` = 临时会话(每 turn 独立,终了即焚)。
//! **S1 token 账 + 前缀守卫(同日精简版落地)**:`tokens` 账存已入 KV 的
//! token 原文,`guard()` 比对新 prompt 前缀 —— 失配(客户端改写历史/
//! 模板渲染不稳定)**回退全量重算**(正确性优先,缓存命中其次);
//! 真前缀匹配/radix 树随 M2 continuous batching 立项。

use owl_iface::contract::ModelError;

use crate::pool::Store;
use crate::pool::TextDelete;
use crate::{BlockClass, KvBlockConfig, KvBlockStore, PoolLayout, StoreCore};

mod ingress;
mod sessions;
pub(crate) mod turn_gate;
pub use ingress::{TurnLazySeed, TurnPrefixReusePlan, TurnPrefixStartPlan};
pub(crate) use sessions::SessionStore;

/// 会话账错误（契约面 `ModelError`；不是存储 I/O 的 `StoreError`）。
type Result<T> = std::result::Result<T, ModelError>;

mod agent;
mod table;
mod tags;
pub use tags::block_tags_pos;

/// store 给冷会话排的序（分高/先后由 store 定；engine 只按此序执行）。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ColdSessionRank {
    /// 会话 id。
    pub session: u64,
    /// store 打分（当前 = 最近使用 tick；越小越冷）。
    pub last_use: u64,
    /// store 选的过期锚点（状态账与布局取较深者）。
    pub anchor: Option<(usize, crate::SnapKey)>,
    /// 会话 token 长度。
    pub tokens_len: usize,
    /// 会话名下快照数。
    pub snap_count: usize,
    /// 是否含设备驻留块。
    pub has_device: bool,
    /// 链块数。
    pub chain_blocks: usize,
    /// 链尾内容身份（无完整块 = `None`）。
    pub tail: Option<crate::ChainHash>,
    /// 链尾连续可丢设备块数。
    pub device_span: usize,
}

/// **一次 turn 的快照布局收口输入**（全部来自 engine 的生命周期事实）。
#[derive(Clone, Debug)]
pub struct TurnSnapLayoutInput<'a> {
    /// 页宽（token/块）。
    pub page: usize,
    /// 链尾边界（本 turn 末的完整页偏移）。
    pub tail_at: usize,
    /// 本 turn prefill 起点（复用边界；页对齐由 store 再裁）。
    pub matched: usize,
    /// 布局候选（消息边界 / 图锚点 / prompt 末页）。
    pub candidates: &'a [usize],
    /// turn 执行副本（turn 末收口）；submit 期为 `None`（读会话账）。
    pub working: Option<(&'a [usize], &'a [Option<crate::SnapKey>])>,
    /// 本 turn 最新尾快照（engine `last_snap`）。
    pub old_tail: Option<(usize, crate::SnapKey)>,
    /// 本 turn 起跑复用的边界快照（engine `reuse_snap`）—— 必留。
    pub reuse_anchor: Option<(usize, crate::SnapKey)>,
    /// 旧键能否按 offset 沿用（leave-gap / 删图轮 = false）。
    pub offset_carry: bool,
    /// 只沿用**该 token 偏移以内**的旧布局键（0 = 不限）。
    ///
    /// 用于 submit 期：只带“当前 prompt 公共前缀”内的旧点/键，生成段回填
    /// 可能因 BPE 接缝不同而在尾前失配（`session_prefix` 是 engine 的事实）。
    pub carry_until: usize,
}

/// `plan_turn_snap_layout` 的结果：布局 + 键 + 需要 engine 执行释放的旧键。
#[derive(Clone, Debug, Default)]
pub struct TurnSnapLayout {
    /// 布局点（升序，页对齐）。
    pub points: Vec<usize>,
    /// 与 `points` 同序的角色。
    pub roles: Vec<crate::SnapRole>,
    /// 与 `points` 同序的快照键（`None` = 未拍/已逐出）。
    pub keys: Vec<Option<crate::SnapKey>>,
    /// 布局外 Durable 旧键（engine 按票释放设备槽/内容）。
    pub drop_keys: Vec<crate::SnapKey>,
    /// 角色/会话 holder 重分类成功数（打点用）。
    pub reclassified: usize,
    /// 键已不在账（残影清理）数（打点用）。
    pub reclass_miss: usize,
    /// 预算不足导致间距放宽。
    pub degraded: bool,
    /// 实际生效间距（页）。
    pub effective_density_pages: usize,
    /// 分叉锚点缺口数。
    pub missing_anchors: usize,
}

pub(crate) use agent::{clamp_prefix_outside_images, AgentSession};
pub use agent::{ImgSpan, Pos3};
pub use table::{carry_msg_snap_keys, SessionAssets, SessionTable, MATCH_TAIL_TOLERANCE};

// ===========================================================================
// Store(2026-10-14 拆分自 running.rs:Engine 万能结构体
// 按状态域拆解 —— 本节收编**会话账 + 双块账房**及其复合操作)
// ===========================================================================

/// KV 块账房几何(boot 一次;S3-3 后 engine 只认 `KvBlockStore`,`KvStore` 收成 store 内部件)。
pub struct BankPlan {
    /// 池块容量(**管理面**页数)
    pub nb: usize,
    /// 单块 token 数(页)
    pub page: usize,
    /// target 池每页字节(`StatePool::block_bytes()`)
    pub block_bytes: usize,
    /// MTP 池每页字节(`StatePool::mtp_block_bytes()`;未开 = 0)
    pub mtp_block_bytes: usize,
    /// paged 池(legacy 无块表)
    pub paged: bool,
    /// MTP 草稿链页池启用
    pub mtp: bool,
    /// MTP 草稿 KV 物理环(占位不向 KvBlockStore 领页;表由 ring 映射)
    pub mtp_ring: bool,
    /// **草稿链的内容寻址复用**（`[spec] mtp_chain_reuse`；false = 每会话重建）
    pub mtp_reuse: bool,
    /// 前缀缓存开关(容量策略见 [`crate::CachePolicy`])
    pub prefix_cache: bool,
    /// target 块账房宿主层预算(字节;0 = 关层,REQ C4 默认关)
    pub host_bytes: usize,
    /// **TP world**(2026-10-20):宿主层每条链占 `world` 个平面
    /// (单卡 1;双 rank 2 ⇒ 单链宿主字节 = world × 单页,**预算语义不变**)。
    pub world: usize,
    /// **流水线段数**（PP；2026-12-13 B1）：1 = 单段 / TP 双 rank 镜像；
    /// 2 = layer split（两块设备池）。
    ///
    /// 为什么 store 要知道：块账（`StoreCore`/`KvBlockStore`）是**单本**的，而
    /// 双段的宿主层/盘层要各自一本 —— 未接线前必须在这里**响亮拒**，
    /// 不能拿单本的字节数去算两段的预算。
    pub stages: usize,
    /// **每段每页字节**（`stages > 1` 时长度必须 == `stages`；空 = 单段）。
    ///
    /// `block_bytes` 仍是**保守口径**（= 两者 max），预算/宿主账用它；
    /// 本字段只给诊断与“两段差多少显存”的账（v1 两段 `nb` 取 min）。
    pub stage_block_bytes: Vec<usize>,
}

/// **同会话前缀查询的产物**（`Store::session_prefix_hit`）。
///
/// `positioned` 是查询时的会话事实：gapped 链或本 turn 带位置洞。调用方据此
/// 决定是否采用 session-local 快路；`common` 只用于诊断日志，不参与复用面。
pub(crate) struct SessionPrefixHit {
    /// 内容树 / session-local 合并后的块命中。
    pub hit: crate::ChainHit,
    /// 两个账域召回面（KV + 快照）。
    pub recall: crate::RecallHit,
    /// 本次是否走 gapped/session-local 语义。
    pub positioned: bool,
    /// 会话 tokens 与 prompt 的公共前缀（token 数）。
    pub common: usize,
}

/// **会话只读视图**（一次取齐常用字段；借用 store，零大数组复制）。
#[derive(Clone, Copy, Debug)]
pub struct SessionView<'a> {
    /// 已入 KV 的 token 账（prompt + 生成）。
    pub tokens: &'a [u32],
    /// 逐 token 位置账。
    pub positions: &'a [[i32; 3]],
    /// 会话当前设备块表（turn 内有效）。
    pub block_table: &'a [u32],
    /// 逐块内容身份。
    pub block_hashes: &'a [crate::ChainHash],
    /// 图像段账。
    pub img_spans: &'a [ImgSpan],
    /// pad 区间账。
    pub pads: &'a [(usize, usize)],
    /// 持久快照布局点。
    pub msg_snaps: &'a [usize],
    /// 与布局点同序的快照键。
    pub msg_snap_keys: &'a [Option<crate::SnapKey>],
    /// 尾锚点快照。
    pub tail_snap: Option<crate::SnapKey>,
    /// 尾锚点 offset。
    pub tail_at: Option<usize>,
    /// 最大绝对位置。
    pub max_pos: i32,
    /// LRU 触达时间。
    pub last_use: u64,
    /// 链哈希游标完整块数。
    pub chain_blocks: usize,
    /// 链哈希游标尾身份。
    pub chain_tail: crate::ChainHash,
}

/// `eval_session_prefix` 的返回值 + `touch=true` 调用方所需日志事实。
struct SessionPrefixEval {
    result: SessionPrefixHit,
    local_used: bool,
    rebuilt_blocks: Option<usize>,
    truncated: Option<(usize, usize)>,
    local_none_log: Option<(usize, usize, usize, usize)>,
}

impl Default for SessionPrefixEval {
    fn default() -> Self {
        Self {
            result: SessionPrefixHit {
                hit: crate::ChainHit::default(),
                recall: crate::RecallHit {
                    kv_tier: None,
                    snap_tier: None,
                    blocks: 0,
                },
                positioned: false,
                common: 0,
            },
            local_used: false,
            rebuilt_blocks: None,
            truncated: None,
            local_none_log: None,
        }
    }
}

/// **leave-gap 删除后的会话重写包**（`Store::commit_image_gap`）。
///
/// engine 只负责算新链/位置账；旧 target/MTP 表的摘除与释放留在 Store，
/// 避免调用方同时持有会话、target 块账房和 MTP 块账房三把可变引用。
pub struct ImageGapCommit {
    /// 发起本次 leave-gap 的排队 turn（布局写回排队账用；必须与 `sid` 同会话）。
    pub turn: u64,
    /// 新链的逐块内容身份（与 `block_table` 等长）。
    pub block_hashes: Vec<crate::ChainHash>,
    /// 新链覆盖的 prompt 前缀（padded token）。
    pub tokens: Vec<u32>,
    /// 新 target 块表。
    pub block_table: Vec<u32>,
    /// 与 `tokens` 等长的位置账。
    pub positions: Vec<[i32; 3]>,
    /// 删除后的图像段账。
    pub img_spans: Vec<ImgSpan>,
    /// 删除后的 pad 区间账。
    pub pads: Vec<(usize, usize)>,
    /// 内容身份参考边界（prompt 段长度）。
    pub prompt_boundary: usize,
    /// 页宽（链游标 seed 用）。
    pub page: usize,
    /// 新链尾内容身份。
    pub tail_hash: crate::ChainHash,
    /// 重映射后的快照布局点。
    pub msg_snaps: Vec<usize>,
    /// 与 `msg_snaps` 同序的快照角色。
    pub msg_snap_roles: Vec<crate::SnapRole>,
    /// 与 `msg_snaps` 同序的快照键。
    pub msg_snap_keys: Vec<Option<crate::SnapKey>>,
    /// 新尾锚点。
    pub tail_snap: Option<crate::SnapKey>,
    /// 新尾锚点 token offset。
    pub tail_at: Option<usize>,
}

/// **一次链游标推进的产物**（`Store::advance_session_chain`）。
pub struct ChainAdvance {
    /// 推进后的链尾快照键。
    pub key: crate::SnapKey,
    /// 本次新增的逐块身份 + 块号。
    pub per_block: Vec<(crate::ChainHash, usize)>,
    /// 推进前的链尾（增量登记起点）。
    pub parent0: crate::ChainHash,
}

/// **快照边界推进的合并产物**（`Store::advance_snap_boundary`）。
///
/// engine 一次调用拿齐：边界键、逐块身份、会话块表、以及在飞链增量发布
/// 的计数；不再在 `capture_gdn_snap_tail` 里多次拆读 `session_opt` / 分步
/// 调 `register_chain_inc_tagged` + `set_owner`。
pub struct SnapBoundaryAdvance {
    /// 推进后的链尾快照键。
    pub key: crate::SnapKey,
    /// 本次新增的逐块身份 + 块号。
    pub per_block: Vec<(crate::ChainHash, usize)>,
    /// 推进后会话块表快照（索引采集要物理页）。
    pub block_table: Vec<u32>,
    /// 在飞链增量发布结果（inserted, evicted）；未发布 = None。
    pub chain_inc: Option<(usize, usize)>,
}

/// **turn 收口时的会话账提交包**（`Store::commit_turn_ledger`）。
///
/// 引用字段由调用方持有；快照布局/尾锚点由 store 自持的 active turn_gate
/// 按 `turn` 读取，engine 不能另传一套镜像数组。
pub struct TurnLedgerCommit<'a> {
    /// 正在收口的活跃 turn id（store 据此读自持的快照布局）。
    pub turn: u64,
    /// 本 turn 的完整 prompt。
    pub prompt_ids: &'a [u32],
    /// 本 turn 生成段。
    pub out: &'a [u32],
    /// 本 turn 的位置账。
    pub positions: &'a [[i32; 3]],
    /// 图像段账。
    pub img_spans: Vec<ImgSpan>,
    /// pad 区间账。
    pub img_pads: Vec<(usize, usize)>,
}

/// **中断前缀落账包**（`Store::commit_written_prefix`）。
///
/// engine 只报**完整事实**（请求写入到 fed、完整位置/图像/pad）；
/// 快照布局取自 store 自持的 active turn_gate，边界 clamp（不切半张图/半块 pad）、
/// 过滤（只留前缀内段/布局点）与尾锚点选择全部由 store 内部完成。
pub struct WrittenPrefixCommit<'a> {
    /// 正在中断收口的活跃 turn id（store 据此读自持的快照布局）。
    pub turn: u64,
    /// 本 turn 的完整 prompt。
    pub prompt_ids: &'a [u32],
    /// 请求写入的 prompt 前缀长度（= act.fed.min(prompt.len())，未 clamp）。
    pub requested_written: usize,
    /// 位置账（完整 prompt）。
    pub positions: &'a [[i32; 3]],
    /// 完整图像段账（未过滤）。
    pub img_spans: Vec<ImgSpan>,
    /// 完整 pad 区间账（未过滤）。
    pub img_pads: Vec<(usize, usize)>,
}

/// 历史账公共不变量校验（写账前，失败不改任何字段）。
fn validate_media_ledger(
    what: &str,
    sid: u64,
    token_len: usize,
    spans: &[ImgSpan],
    pads: &[(usize, usize)],
) -> Result<()> {
    let mut cursor = 0usize;
    let mut pad_total = 0usize;
    for &(lo, hi) in pads {
        if lo >= hi || hi > token_len || lo < cursor {
            return Err(ModelError::EngineInvariant {
                what: format!(
                    "{what}: session={sid} pad [{lo},{hi}) 非法(token_len={token_len}, cursor={cursor})"
                ),
            });
        }
        cursor = hi;
        pad_total = pad_total.saturating_add(hi - lo);
    }
    let visible = token_len.saturating_sub(pad_total);
    let mut prev_end = 0usize;
    for sp in spans {
        if sp.start >= sp.end || sp.end > token_len || sp.start < prev_end {
            return Err(ModelError::EngineInvariant {
                what: format!(
                    "{what}: session={sid} 图像段 [{},{}) 非法(token_len={token_len}, prev_end={prev_end})",
                    sp.start, sp.end
                ),
            });
        }
        if sp.text_start >= sp.text_end || sp.text_end > visible {
            return Err(ModelError::EngineInvariant {
                what: format!(
                    "{what}: session={sid} 图像段文本坐标 [{},{}) 非法(visible={visible})",
                    sp.text_start, sp.text_end
                ),
            });
        }
        prev_end = sp.end;
    }
    Ok(())
}

fn validate_snap_layout(
    what: &str,
    sid: u64,
    max_at: usize,
    points: &[usize],
    roles: &[crate::SnapRole],
    keys: &[Option<crate::SnapKey>],
) -> Result<()> {
    if points.len() != roles.len() || points.len() != keys.len() {
        return Err(ModelError::EngineInvariant {
            what: format!(
                "{what}: session={sid} 快照布局三列不等长 points={} roles={} keys={}",
                points.len(),
                roles.len(),
                keys.len()
            ),
        });
    }
    let mut prev = 0usize;
    for (i, &at) in points.iter().enumerate() {
        if at > max_at {
            return Err(ModelError::EngineInvariant {
                what: format!(
                    "{what}: session={sid} 布局点[{i}]={at} 超出前缀上限 {max_at}"
                ),
            });
        }
        if i > 0 && at < prev {
            return Err(ModelError::EngineInvariant {
                what: format!(
                    "{what}: session={sid} 布局点非升序 i={i} at={at} prev={prev}"
                ),
            });
        }
        prev = at;
    }
    Ok(())
}


/// **双段（layer split）的账本边界**（2026-12-13 B1；纯校验，可单测）。
///
/// 块账是单本的；宿主层/盘层/TP 平面都假定“一条链 = 一本账”。双段要么两本账，
/// 要么两段同 `nb` 且只用设备池 —— v1 选后者，未接线的组合必须在这里响亮拒。
fn check_stage_accounting(plan: &BankPlan) -> Result<()> {
    if plan.stages <= 1 {
        return Ok(());
    }
    if plan.world > 1 {
        return Err(ModelError::Msg(format!(
            "store: stages={} × world={} 未接线（TP×PP 组合）；双段必须是 world = 1",
            plan.stages, plan.world
        )));
    }
    if plan.host_bytes > 0 {
        return Err(ModelError::Msg(format!(
            "store: stages={} 时宿主层未接线（host_bytes={}）；\
             layer split v1 只接设备池，请把 store.ram_pool_size 设为 0",
            plan.stages, plan.host_bytes
        )));
    }
    if plan.stage_block_bytes.len() != plan.stages {
        return Err(ModelError::Msg(format!(
            "store: stages={} 但 stage_block_bytes 长了 {}（两段必须各报一页字节）",
            plan.stages,
            plan.stage_block_bytes.len()
        )));
    }
    // 块账只描述**主位（首段）**那本账域；`stage_block_bytes` 里第 0 项必须与它一致，
    // 其余段只作诊断（两段每页字节天然不同：各自只含本段层）。
    let primary = plan.stage_block_bytes.first().copied().unwrap_or(0);
    if plan.block_bytes != primary {
        return Err(ModelError::Msg(format!(
            "store: block_bytes={} ≠ stage_block_bytes[0]={}（块账口径 = 主位池；\
             其余段只作诊断，不能拿来当保守上限 —— 会与 per-token 预算矛盾）",
            plan.block_bytes, primary
        )));
    }
    Ok(())
}

/// **把历史块身份映射成载体槽表**（缺块 = cache miss ⇒ `None`）。
///
/// `Host` / `Disk` 都是可回灌载体，槽位留 `None`；只有 `Unknown` 表示旧账
/// 已不接内容树，整条旧链不可复用。其余错误上抛。
fn full_chain_slots(
    session: u64,
    hashes: &[crate::ChainHash],
    mut carrier: impl FnMut(crate::ChainHash) -> crate::StoreResult<crate::Carrier>,
) -> Result<Option<Vec<Option<u32>>>> {
    let mut slots: Vec<Option<u32>> = Vec::with_capacity(hashes.len());
    for (i, h) in hashes.iter().enumerate() {
        match carrier(*h) {
            Ok(crate::Carrier::Device(slot)) => slots.push(Some(slot)),
            Ok(crate::Carrier::Host) | Ok(crate::Carrier::Disk) => slots.push(None),
            Err(crate::StoreError::Unknown(_)) => {
                owl_shared::log_warn!(
                    "img-evict",
                    "full-chain 缺块:session={session:#x} block={i} hash={h:?} ⇒ None（回退前缀复用/重算）"
                );
                return Ok(None);
            }
            Err(e) => return Err(e.into()),
        }
    }
    Ok(Some(slots))
}

impl Store {
    /// **按槽位补丁修改 target 块表**（stage-in / offload 回滚的唯一入口）。
    ///
    /// 所有下标/槽号先全量校验，再统一写入；失败不留半截表。占位槽
    /// (`HOST_PLACEHOLDER`) 合法，真槽必须落在设备池容量内。
    /// engine 只报**实际回灌/回滚的槽事实**（`(块下标, 内容身份, 槽)`）；
    /// store 校验身份与下标后写入块表。engine 不得自行改 `block_table`。
    pub fn patch_block_slots(
        &mut self,
        sid: u64,
        patches: &[(usize, crate::ChainHash, u32)],
    ) -> Result<()> {
        let total = self.core.kv_blocks.slots_total();
        let s = self.sessions.session_mut(sid)?;
        let mut seen = std::collections::BTreeSet::new();
        for (idx, hash, slot) in patches {
            if *idx >= s.block_table.len() {
                return Err(ModelError::EngineInvariant {
                    what: format!(
                        "patch_block_slots: session={sid} 下标 {idx} 越界(表长 {})",
                        s.block_table.len()
                    ),
                });
            }
            if !seen.insert(*idx) {
                return Err(ModelError::EngineInvariant {
                    what: format!("patch_block_slots: session={sid} 下标 {idx} 重复"),
                });
            }
            if s.block_hashes.get(*idx) != Some(hash) {
                return Err(ModelError::EngineInvariant {
                    what: format!(
                        "patch_block_slots: session={sid} 下标 {idx} 身份不符(账 {:?} / 报 {:?})",
                        s.block_hashes.get(*idx),
                        hash
                    ),
                });
            }
            if !crate::KvBlockStore::is_host_placeholder(*slot) && *slot as usize >= total {
                return Err(ModelError::EngineInvariant {
                    what: format!("patch_block_slots: session={sid} 槽 {slot} 越界(共 {total} 槽)"),
                });
            }
        }
        for (idx, _, slot) in patches {
            s.block_table[*idx] = *slot;
        }
        Ok(())
    }

    /// **替换 target 块表前缀**（coverage 视图 sink/in 的唯一入口）。
    ///
    /// 只允许覆盖已存在的前缀，不允许借机增长/缩短会话表；槽号先全量校验。
    pub fn commit_block_table_prefix(&mut self, sid: u64, prefix: &[u32]) -> Result<()> {
        let total = self.core.kv_blocks.slots_total();
        let s = self.sessions.session_mut(sid)?;
        if prefix.len() > s.block_table.len() {
            return Err(ModelError::EngineInvariant {
                what: format!(
                    "commit_block_table_prefix: session={sid} prefix={} > 表长 {}",
                    prefix.len(),
                    s.block_table.len()
                ),
            });
        }
        for &slot in prefix {
            if !crate::KvBlockStore::is_host_placeholder(slot) && slot as usize >= total {
                return Err(ModelError::EngineInvariant {
                    what: format!(
                        "commit_block_table_prefix: session={sid} 槽 {slot} 越界(共 {total} 槽)"
                    ),
                });
            }
        }
        s.block_table[..prefix.len()].copy_from_slice(prefix);
        Ok(())
    }

    /// **发布会话链到共享树**（sessions + core 复合口）。
    /// 位置账与 token 账不齐 = 拒绝发布（返回 None），由调用方决定日志。
    pub fn publish_session_chain(
        &mut self,
        session: u64,
        page: usize,
    ) -> Result<Option<crate::kv::CacheUpdate>> {
        let page = page.max(1);
        let Some(s) = self.sessions.get(session) else {
            return Ok(None);
        };
        if s.positions.len() != s.tokens.len() {
            return Ok(None);
        }
        let tags = tags::block_tags_pos(s.tokens.len(), page, &s.img_spans, &s.positions);
        let up = self.core.kv_blocks.register_chain_owned_tagged(
            &s.tokens,
            &s.block_table,
            s.id,
            &tags,
        )?;
        Ok(Some(up))
    }

    /// **同会话前缀纯查询**（内容树 + session-local 快路一次算完）。
    ///
    /// 只读：不 touch 树、不记命中计数、不写日志；`plan_*` / 准入保护面用它。
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn session_prefix_peek(
        &self,
        sid: u64,
        prompt: &[u32],
        tags: &[crate::BlockTag],
        session_tags: &[crate::BlockTag],
        prompt_positions: &[[i32; 3]],
        positions_gap: bool,
        page: usize,
        turn_id: u64,
    ) -> Result<SessionPrefixHit> {
        let (tree_hit, tree_recall) = self
            .core
            .lookup_prefix_tagged(prompt, tags)
            .map_err(ModelError::from)?;
        let eval = self.eval_session_prefix(
            sid,
            prompt,
            tags,
            session_tags,
            prompt_positions,
            positions_gap,
            page,
            turn_id,
            tree_hit,
            tree_recall,
        )?;
        Ok(eval.result)
    }

    /// 同会话前缀查询（`touch=true` 刷新树 LRU 并记命中；`false` 为 plan 纯查询）。
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn session_prefix_hit(
        &mut self,
        sid: u64,
        prompt: &[u32],
        tags: &[crate::BlockTag],
        session_tags: &[crate::BlockTag],
        prompt_positions: &[[i32; 3]],
        positions_gap: bool,
        page: usize,
        turn_id: u64,
        touch: bool,
    ) -> Result<SessionPrefixHit> {
        let (tree_hit, tree_recall) = if touch {
            self.core
                .match_prefix_tagged(prompt, tags)
                .map_err(ModelError::from)?
        } else {
            self.core
                .lookup_prefix_tagged(prompt, tags)
                .map_err(ModelError::from)?
        };
        let eval = self.eval_session_prefix(
            sid,
            prompt,
            tags,
            session_tags,
            prompt_positions,
            positions_gap,
            page,
            turn_id,
            tree_hit,
            tree_recall,
        )?;
        if touch {
            if let Some(blocks) = eval.rebuilt_blocks {
                owl_shared::log_info!(
                    "kvmem",
                    "session-local 从 hashes 重建(设备前缀):session={:#x} turn={} blocks={}",
                    sid,
                    turn_id,
                    blocks
                );
            }
            if let Some((full, usable)) = eval.truncated {
                owl_shared::log_info!(
                    "img-evict",
                    "session-local 截断:session={:#x} turn={} full={} usable={} 块(page={} tok) ⇒ 从该块前复用",
                    sid,
                    turn_id,
                    full,
                    usable,
                    page
                );
            }
            if let Some(none_log) = eval.local_none_log {
                owl_shared::log_info!(
                    "img-evict",
                    "session-local 未用:session={:#x} turn={} chain={} bh={} table={} common={} blocks={} tree_m={}",
                    sid,
                    turn_id,
                    none_log.0,
                    none_log.1,
                    none_log.2,
                    eval.result.common,
                    eval.result.common / page,
                    none_log.3
                );
            }
            if eval.local_used {
                let hit = &eval.result.hit;
                self.core
                    .kv_blocks
                    .touch_chains(&hit.hashes[..hit.matched_blocks]);
                owl_shared::counter_add!("kvmem.session_local_hit", 1);
                owl_shared::counter_add!("kvmem.session_local_blocks", hit.matched_blocks as u64);
            }
        }
        Ok(eval.result)
    }

    /// 纯查询求值（`&self`）：返回结果 + 需由 `touch=true` 调用方补做的日志事实。
    #[allow(clippy::too_many_arguments)]
    fn eval_session_prefix(
        &self,
        sid: u64,
        prompt: &[u32],
        tags: &[crate::BlockTag],
        session_tags: &[crate::BlockTag],
        prompt_positions: &[[i32; 3]],
        positions_gap: bool,
        page: usize,
        _turn_id: u64,
        tree_hit: crate::ChainHit,
        tree_recall: crate::RecallHit,
    ) -> Result<SessionPrefixEval> {
        let tree_matched_blocks = tree_hit.matched_blocks;
        let s = self
            .sessions
            .get(sid)
            .ok_or_else(|| ModelError::EngineInvariant {
                what: format!("session_prefix_hit: 会话 {sid} 不在账"),
            })?;
        let positioned = s.local_chain || positions_gap;
        if !positioned {
            return Ok(SessionPrefixEval {
                result: SessionPrefixHit {
                    hit: tree_hit,
                    recall: tree_recall,
                    positioned,
                    common: 0,
                },
                ..SessionPrefixEval::default()
            });
        }

        let common = s
            .tokens
            .iter()
            .zip(prompt.iter())
            .take_while(|(a, b)| a == b)
            .count();
        let mut local = s.local_chain_hit(page, common);
        let mut rebuilt_blocks = None;
        // turn 末 table 已释放，但 gapped 链的 block_hashes 仍保留：用
        // hashes + store 层账重建连续前缀；设备给真槽，宿主给 None。
        if local.is_none() && !s.block_hashes.is_empty() {
            let limit = s.block_hashes.len().min(common / page);
            let mut slots: Vec<Option<u32>> = Vec::new();
            for h in s.block_hashes.iter().take(limit) {
                match self.core.carrier_of(*h) {
                    Ok(crate::Carrier::Device(slot)) => slots.push(Some(slot)),
                    // **Disk 也是可回灌载体**（2026-12-16 定谳）：
                    // `execute_begin` 的 `pending_loads` 会走
                    // `fill_kv_window`（盘→宿主）+ `plan_onload`（宿主→设备）。
                    // 旧实现把 Disk 当断点 ⇒ 设备前缀之后只要有一块被
                    // checkpoint/驱逐到盘，整条 session-local 链就只剩设备前缀
                    // （现场：150957 tok 的会话只认出 328 块，随后全量重建）。
                    Ok(crate::Carrier::Host) | Ok(crate::Carrier::Disk) => slots.push(None),
                    Err(crate::StoreError::Unknown(_)) => break,
                    Err(e) => return Err(e.into()),
                }
            }
            let blocks = slots.len();
            if blocks > 0 {
                rebuilt_blocks = Some(blocks);
                local = Some(crate::ChainHit {
                    matched_blocks: blocks,
                    slots,
                    hashes: s.block_hashes[..blocks].to_vec(),
                });
            }
        }

        let mut truncated = None;
        if let Some(h) = local.as_mut() {
            let full = h.matched_blocks;
            let mut usable = full;
            for i in 0..full {
                let lo = i * page;
                let hi = lo + page;
                let tag_ok = session_tags
                    .get(i)
                    .zip(tags.get(i))
                    .is_some_and(|(a, b)| a == b);
                let pos_ok = s
                    .positions
                    .get(lo..hi)
                    .zip(prompt_positions.get(lo..hi))
                    .is_some_and(|(a, b)| a == b);
                if !tag_ok || !pos_ok {
                    usable = i;
                    break;
                }
            }
            if usable == 0 {
                local = None;
            } else {
                if usable < full {
                    truncated = Some((full, usable));
                }
                h.matched_blocks = usable;
                h.hashes.truncate(usable);
                h.slots.truncate(usable);
            }
        }

        match local {
            Some(hit) => {
                let blocks = hit.matched_blocks;
                let snap_tier = self
                    .core
                    .snapshot
                    .state
                    .locate(crate::SnapKey::at_boundary(hit.hashes[blocks - 1]));
                let kv_tier = if hit.slots.iter().any(|x| x.is_some()) {
                    Some(crate::Tier::Gpu)
                } else {
                    Some(crate::Tier::Host)
                };
                Ok(SessionPrefixEval {
                    result: SessionPrefixHit {
                        hit,
                        recall: crate::RecallHit {
                            kv_tier,
                            snap_tier,
                            blocks,
                        },
                        positioned,
                        common,
                    },
                    local_used: true,
                    rebuilt_blocks,
                    truncated,
                    ..SessionPrefixEval::default()
                })
            }
            None => Ok(SessionPrefixEval {
                result: SessionPrefixHit {
                    hit: tree_hit,
                    recall: tree_recall,
                    positioned,
                    common,
                },
                local_none_log: Some((
                    s.chain.blocks(),
                    s.block_hashes.len(),
                    s.block_table.len(),
                    tree_matched_blocks,
                )),
                ..SessionPrefixEval::default()
            }),
        }
    }

    /// **前缀命中后的链落账**：对驻留块加引用，释放旧 target/MTP 表，
    /// 重开链并写入本次复用面。
    ///
    /// `chain` / `hashes` 必须与 `m` 同长；占位槽不参与引用账（回灌侧
    /// `alloc_slot + rebind` 会建立）。所有失败都在会话表被替换前上抛。
    pub fn commit_session_prefix(
        &mut self,
        sid: u64,
        m: usize,
        chain: &[u32],
        hashes: &[crate::ChainHash],
        tail: crate::ChainHash,
    ) -> Result<()> {
        if m == 0 || m > chain.len() || m > hashes.len() {
            return Err(ModelError::EngineInvariant {
                what: format!(
                    "commit_session_prefix 长度不一致：session={sid} m={m} table={} hashes={}",
                    chain.len(),
                    hashes.len()
                ),
            });
        }
        if hashes[m - 1] != tail {
            return Err(ModelError::EngineInvariant {
                what: format!(
                    "commit_session_prefix: session={sid} tail={tail:?} ≠ hashes[m-1]={:?}",
                    hashes[m - 1]
                ),
            });
        }
        self.core
            .carrier_of(tail)
            .map_err(|e| ModelError::EngineInvariant {
                what: format!("commit_session_prefix: session={sid} 尾 {tail:?} 不在缓存树: {e}"),
            })?;
        for &slot in &chain[..m] {
            if !crate::KvBlockStore::is_host_placeholder(slot) {
                self.core.kv_blocks.incref(slot)?;
            }
        }
        let (mut old_mtp, mut old_table) = {
            let s = self.sessions.session_mut(sid)?;
            (
                std::mem::take(&mut s.mtp_block_table),
                std::mem::take(&mut s.block_table),
            )
        };
        // **草稿链前缀复用**（2026-12-11）：草稿链页池只有一份满 ctx 的量，
        // 而"新会话重建整条链"会让 235k 需要 2×7360 页（池 8192）⇒ 首请求即拒。
        // 草稿链的前缀内容与 target 一样是**纯函数**（同 token 前缀 ⇒ 同 hidden
        // ⇒ 同链行），所以可以直接按内容身份借：
        //   ① 同会话续写：旧表就够长 ⇒ 留前 `m` 页（引用在我们手里，先 +1 再整体还）；
        //   ② 跨会话：从内容寻址面**领走**（所有权转移，不再 +1）。
        // 失败一律**退回重建**（空表 ⇒ extend 会写满整条链），不影响正确性。
        let inherited: Vec<u32> = if old_mtp.len() >= m {
            let keep = old_mtp[..m].to_vec();
            let mut ok = true;
            for &p in &keep {
                if let Err(e) = self.sessions.mtp_incref_page(p) {
                    owl_shared::log_debug!("store", "草稿链同会话复用跳过（{e}）");
                    ok = false;
                    break;
                }
            }
            if ok {
                keep
            } else {
                Vec::new()
            }
        } else {
            self.sessions.mtp_chain_take(tail, m)?.unwrap_or_default()
        };
        if inherited.len() == m {
            owl_shared::log_info!(
                "store",
                "草稿链前缀复用:session={sid} 借到 {m} 页（extend 面从 {m} 页起）"
            );
            owl_shared::metrics::with_metrics_store(|mt| {
                mt.counter_add("store.mtp_chain.reuse_pages", m as u64, file!(), line!())
            });
        }
        self.sessions.mtp_release_table(&mut old_mtp)?;
        self.core.kv_blocks.release_table(&mut old_table)?;
        let old = self.sessions.take(sid)?;
        let mut next = old.reopen_chain()?;
        next.chain.seed(m, tail);
        next.block_table = chain[..m].to_vec();
        next.block_hashes = hashes[..m].to_vec();
        next.mtp_inherited_pages = inherited.len();
        next.mtp_block_table = inherited;
        self.sessions.put(next)
    }

    /// **leave-gap 删除后的会话重写**（唯一入口）。
    ///
    /// 与旧闭包语义逐项一致：先归还旧 MTP 表（失败则不改会话），再写
    /// token/位置/快照布局，最后摘下旧 target 表并交还KV 块账房。
    pub fn commit_image_gap(&mut self, sid: u64, c: ImageGapCommit) -> Result<()> {
        // 先校验再改引用账：失败时绝不留下半截块表/槽引用。
        if self.sessions.get(sid).is_none() {
            return Err(ModelError::EngineInvariant {
                what: format!("commit_image_gap: 会话账缺失(会话 {sid} 不在账)"),
            });
        }
        if c.positions.len() != c.tokens.len() {
            return Err(ModelError::EngineInvariant {
                what: format!(
                    "位置账长度 {} ≠ token 账 {}（会话 {sid}）",
                    c.positions.len(),
                    c.tokens.len()
                ),
            });
        }
        if c.page == 0 || c.tokens.len() % c.page != 0 {
            return Err(ModelError::EngineInvariant {
                what: format!(
                    "commit_image_gap: session={sid} token {} 非页对齐(page={})",
                    c.tokens.len(),
                    c.page
                ),
            });
        }
        if c.prompt_boundary > c.tokens.len() {
            return Err(ModelError::EngineInvariant {
                what: format!(
                    "commit_image_gap: session={sid} prompt_boundary={} > tokens={}",
                    c.prompt_boundary,
                    c.tokens.len()
                ),
            });
        }
        let full_blocks = c.tokens.len() / c.page;
        if c.block_hashes.len() != full_blocks || c.block_table.len() != full_blocks {
            return Err(ModelError::EngineInvariant {
                what: format!(
                    "commit_image_gap: session={sid} 链长不齐 blocks={} hashes={} table={}",
                    full_blocks,
                    c.block_hashes.len(),
                    c.block_table.len()
                ),
            });
        }
        validate_media_ledger(
            "commit_image_gap",
            sid,
            c.tokens.len(),
            &c.img_spans,
            &c.pads,
        )?;
        // leave-gap 的布局点可包含“本轮 prompt 末页”（> 已复用前缀 cached_len，
        // 该点本轮尚未拍到 ⇒ key=None）；这里只校验三列对齐/升序，不按 tokens
        // 长度截断（tokens 只含已复用前缀）。
        validate_snap_layout(
            "commit_image_gap",
            sid,
            usize::MAX,
            &c.msg_snaps,
            &c.msg_snap_roles,
            &c.msg_snap_keys,
        )?;
        self.check_queued_turn_snap_layout(
            c.turn,
            sid,
            &c.msg_snaps,
            &c.msg_snap_roles,
            &c.msg_snap_keys,
        )?;
        let new_slots: Vec<u32> = c
            .block_table
            .iter()
            .copied()
            .filter(|s| !crate::KvBlockStore::is_host_placeholder(*s))
            .collect();
        let mut added = Vec::with_capacity(new_slots.len());
        for &slot in &new_slots {
            if let Err(e) = self.core.kv_blocks.incref(slot) {
                return Err(match self.rollback_new_slot_refs(&added) {
                    Ok(()) => e.into(),
                    Err(rb) => ModelError::EngineInvariant {
                        what: format!("commit_image_gap: 新槽 incref 失败({e:?}); 回滚失败({rb})"),
                    },
                });
            }
            added.push(slot);
        }

        let mut old_mtp = {
            let s = self.sessions.session_mut(sid)?;
            std::mem::take(&mut s.mtp_block_table)
        };
        if let Err(e) = self.sessions.mtp_release_table(&mut old_mtp) {
            return Err(match self.rollback_new_slot_refs(&added) {
                Ok(()) => e.into(),
                Err(rb) => ModelError::EngineInvariant {
                    what: format!("commit_image_gap: MTP 释放失败({e:?}); 回滚失败({rb})"),
                },
            });
        }

        let gap_snaps = c.msg_snaps.clone();
        let gap_roles = c.msg_snap_roles.clone();
        let gap_keys = c.msg_snap_keys.clone();
        let mut old_table = {
            let s = self.sessions.session_mut(sid)?;
            s.block_hashes = c.block_hashes;
            s.tokens = c.tokens;
            s.prompt_boundary = c.prompt_boundary;
            s.set_img_spans(c.img_spans, c.pads);
            s.chain.seed(s.tokens.len() / c.page.max(1), c.tail_hash);
            s.set_positions(&c.positions)?;
            s.position_epoch = s.position_epoch.wrapping_add(1);
            s.msg_snaps = c.msg_snaps;
            s.msg_snap_roles = c.msg_snap_roles;
            s.msg_snap_keys = c.msg_snap_keys;
            s.tail_snap = c.tail_snap;
            s.tail_at = c.tail_at;
            let old = std::mem::take(&mut s.block_table);
            s.block_table = c.block_table;
            s.local_chain = true;
            old
        };
        self.commit_queued_turn_snap_layout(
            c.turn,
            &gap_snaps,
            &gap_roles,
            &gap_keys,
        );
        if let Err(e) = self.core.kv_blocks.release_table(&mut old_table) {
            return Err(match self.rollback_new_slot_refs(&added) {
                Ok(()) => e.into(),
                Err(rb) => ModelError::EngineInvariant {
                    what: format!("commit_image_gap: 旧表释放失败({e:?}); 回滚失败({rb})"),
                },
            });
        }
        Ok(())
    }

    /// 仅用于 `commit_image_gap` 失败路径：撤销本次预加的槽引用。
    fn rollback_new_slot_refs(&mut self, slots: &[u32]) -> std::result::Result<(), String> {
        let mut first: Option<String> = None;
        for &slot in slots {
            if let Err(e) = self.core.kv_blocks.decref(slot) {
                let msg = format!("slot {slot}: {e:?}");
                owl_shared::log_error!("store-rollback", "leave-gap 槽引用回滚失败: {msg}");
                if first.is_none() {
                    first = Some(msg);
                }
            }
        }
        match first {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }

    /// 从 store 自持 active turn_gate 读取某 turn 的快照布局与尾锚点。
    ///
    /// 会话账写入动词只认这个来源：调用方拿不到也不得另造一份布局数组。
    fn active_turn_snap_facts(
        &self,
        what: &str,
        sid: u64,
        turn: u64,
    ) -> Result<(
        Vec<usize>,
        Vec<crate::SnapRole>,
        Vec<Option<crate::SnapKey>>,
        Option<(usize, crate::SnapKey)>,
    )> {
        let Some(a) = self.turn_gate.active.iter().find(|a| a.turn == turn) else {
            return Err(ModelError::EngineInvariant {
                what: format!("{what}: session={sid} turn={turn} 无活跃快照账"),
            });
        };
        if a.session != sid {
            return Err(ModelError::EngineInvariant {
                what: format!(
                    "{what}: turn={turn} 会话不符 active={} 请求={sid}",
                    a.session
                ),
            });
        }
        let last = a
            .last_snap
            .and_then(|key| a.last_snap_at.map(|at| (at, key)));
        Ok((
            a.msg_snaps.clone(),
            a.msg_snap_roles.clone(),
            a.msg_snap_keys.clone(),
            last,
        ))
    }

    /// **提交中断前缀账**（Abort/中途收口；只改历史账，不碰设备表）。
    ///
    /// 规则全部在 store：先把 `requested_written` clamp 到不切半张图/半块 pad
    /// 的合法边界（`clamp_prefix_outside_images`），再过滤 span/pad/布局点，
    /// 校验不变量后一次落账。布局点来自 store 自持 active turn_gate。
    pub fn commit_written_prefix(
        &mut self,
        sid: u64,
        c: WrittenPrefixCommit<'_>,
    ) -> Result<usize> {
        let WrittenPrefixCommit {
            turn,
            prompt_ids,
            requested_written,
            positions,
            img_spans,
            img_pads,
        } = c;
        if requested_written > prompt_ids.len() {
            return Err(ModelError::EngineInvariant {
                what: format!(
                    "commit_written_prefix: session={sid} requested_written={requested_written} > prompt={}",
                    prompt_ids.len()
                ),
            });
        }
        let (gate_snaps, gate_roles, gate_keys, _) =
            self.active_turn_snap_facts("commit_written_prefix", sid, turn)?;
        let written = clamp_prefix_outside_images(&img_spans, &img_pads, requested_written);
        let spans: Vec<ImgSpan> = img_spans
            .into_iter()
            .filter(|sp| sp.end <= written)
            .collect();
        let pads: Vec<(usize, usize)> = img_pads
            .into_iter()
            .filter(|&(_, hi)| hi <= written)
            .collect();
        validate_media_ledger("commit_written_prefix", sid, written, &spans, &pads)?;
        let mut msg_snaps = Vec::new();
        let mut msg_snap_roles = Vec::new();
        let mut msg_snap_keys = Vec::new();
        for ((at, role), key) in gate_snaps
            .iter()
            .copied()
            .zip(gate_roles.iter().copied())
            .zip(gate_keys.iter().copied())
        {
            if at <= written {
                msg_snaps.push(at);
                msg_snap_roles.push(role);
                msg_snap_keys.push(key);
            }
        }
        validate_snap_layout(
            "commit_written_prefix",
            sid,
            written,
            &msg_snaps,
            &msg_snap_roles,
            &msg_snap_keys,
        )?;
        if positions.is_empty() && written > 0 {
            return Err(ModelError::EngineInvariant {
                what: format!(
                    "commit_written_prefix: session={sid} 位置账为空但前缀 {written} > 0"
                ),
            });
        }
        let positions: Vec<[i32; 3]> = if positions.len() >= written {
            positions[..written].to_vec()
        } else {
            owl_shared::log_warn!(
                "prefix",
                "中断落账:位置账 {} < prompt 前缀 {} ⇒ 位置账清空(session={sid:#x})",
                positions.len(),
                written
            );
            Vec::new()
        };
        let tail = msg_snaps
            .iter()
            .copied()
            .zip(msg_snap_keys.iter().copied())
            .rfind(|(_, key)| key.is_some());
        let s = self.sessions.session_mut(sid)?;
        s.tokens.clear();
        s.tokens.extend_from_slice(&prompt_ids[..written]);
        s.prompt_boundary = written;
        if positions.is_empty() {
            s.positions.clear();
            s.max_pos = 0;
        } else {
            s.set_positions(&positions)?;
        }
        s.set_img_spans(spans, pads);
        match tail {
            Some((at, Some(key))) => {
                s.tail_snap = Some(key);
                s.tail_at = Some(at);
            }
            _ => {
                s.tail_snap = None;
                s.tail_at = None;
            }
        }
        s.msg_snaps = msg_snaps;
        s.msg_snap_roles = msg_snap_roles;
        s.msg_snap_keys = msg_snap_keys;
        Ok(written)
    }

    /// **提交 turn 收口账**（tokens/位置/图像/快照布局一次落账）。
    ///
    /// 快照布局/尾锚点取自 store 自持 active turn_gate；先全量校验
    /// （位置长度 / 媒体段与 pad 账 / 快照布局三列与边界），任何一项失守
    /// 都不改会话字段。
    pub fn commit_turn_ledger(&mut self, sid: u64, c: TurnLedgerCommit<'_>) -> Result<()> {
        let TurnLedgerCommit {
            turn,
            prompt_ids,
            out,
            positions,
            img_spans,
            img_pads,
        } = c;
        let total = prompt_ids.len().saturating_add(out.len());
        if positions.len() != total {
            return Err(ModelError::EngineInvariant {
                what: format!(
                    "commit_turn_ledger: session={sid} 位置账 {} ≠ prompt+generated {total}",
                    positions.len()
                ),
            });
        }
        let (msg_snaps, msg_snap_roles, msg_snap_keys, last_snap) =
            self.active_turn_snap_facts("commit_turn_ledger", sid, turn)?;
        let (last_snap, last_snap_at) = match last_snap {
            Some((at, key)) => (Some(key), Some(at)),
            None => (None, None),
        };
        validate_media_ledger(
            "commit_turn_ledger",
            sid,
            prompt_ids.len(),
            &img_spans,
            &img_pads,
        )?;
        validate_snap_layout(
            "commit_turn_ledger",
            sid,
            total,
            &msg_snaps,
            &msg_snap_roles,
            &msg_snap_keys,
        )?;
        if last_snap_at.is_some_and(|at| at > total) {
            return Err(ModelError::EngineInvariant {
                what: format!(
                    "commit_turn_ledger: session={sid} last_snap_at={last_snap_at:?} > total={total}"
                ),
            });
        }
        let s = self.sessions.session_mut(sid)?;
        s.commit_turn(prompt_ids, out, positions)?;
        s.set_img_spans(img_spans, img_pads);
        if last_snap.is_some() {
            s.tail_snap = last_snap;
            s.tail_at = last_snap_at;
        }
        s.msg_snaps = msg_snaps;
        s.msg_snap_roles = msg_snap_roles;
        s.msg_snap_keys = msg_snap_keys;
        Ok(())
    }

    /// **推进会话链游标**（spec/prefill 边界唯一入口）。
    ///
    /// 同时维护 `block_hashes`：长度与游标对齐时追加，旧账超前时截断，
    /// 结构性不齐则清空并禁用 session-local 复用（响亮留痕）。
    pub(crate) fn advance_session_chain(
        &mut self,
        sid: u64,
        page: usize,
        seg: &[u32],
        full_blocks: usize,
        tags: &[crate::BlockTag],
    ) -> Result<ChainAdvance> {
        let s = self.sessions.session_mut(sid)?;
        let start = s.chain.blocks();
        let parent0 = s.chain.tail();
        let tail = s
            .chain
            .advance(page, seg, full_blocks, tags.get(start..).unwrap_or(&[]))
            .ok_or_else(|| ModelError::EngineInvariant {
                what: format!(
                    "链哈希游标推进失败:sid={sid} start={start} 目标 {full_blocks} 块                      seg={} tags={}",
                    seg.len(),
                    tags.len()
                ),
            })?;
        let mut per_block = Vec::with_capacity(full_blocks.saturating_sub(start));
        let mut parent = parent0;
        for b in start..full_blocks {
            let lo = (b - start) * page;
            parent = crate::kv::hash_block(
                parent,
                &seg[lo..lo + page],
                tags.get(b).copied().unwrap_or(0),
            );
            per_block.push((parent, b));
        }
        debug_assert_eq!(parent, tail, "逐块重放尾哈希须与 advance 一致(身份单源)");
        let mut hashes_ok = s.block_hashes.len() == start;
        if s.block_hashes.len() > start {
            s.block_hashes.truncate(start);
            hashes_ok = true;
        }
        if !hashes_ok {
            owl_shared::log_warn!(
                "snap",
                "block_hashes 长度 {} ≠ 链游标 {}（session={sid:#x}）⇒ 清空;本会话暂不做 session-local 复用",
                s.block_hashes.len(),
                start
            );
            s.block_hashes.clear();
        }
        if hashes_ok {
            s.block_hashes.extend(per_block.iter().map(|(h, _)| *h));
        }
        Ok(ChainAdvance {
            key: crate::SnapKey::at_boundary(tail),
            per_block,
            parent0,
        })
    }

    /// **会话只读视图**：一次返回会话账的常用字段，避免 engine 反复调
    /// `session_tokens` / `session_positions` / `session_block_table` ... 等
    /// 细粒度 getter。视图借用 store，不复制大数组。
    pub fn session_view(&self, sid: u64) -> Result<SessionView<'_>> {
        let s = self.sessions.session(sid)?;
        Ok(SessionView {
            tokens: &s.tokens,
            positions: &s.positions,
            block_table: &s.block_table,
            block_hashes: &s.block_hashes,
            img_spans: &s.img_spans,
            pads: &s.pads,
            msg_snaps: &s.msg_snaps,
            msg_snap_keys: &s.msg_snap_keys,
            tail_snap: s.tail_snap,
            tail_at: s.tail_at,
            max_pos: s.max_pos,
            last_use: s.last_use,
            chain_blocks: s.chain.blocks(),
            chain_tail: s.chain.tail(),
        })
    }

    /// 会话链当前块游标（快照边界幂等检查）。
    pub fn session_chain_blocks(&self, sid: u64) -> Result<usize> {
        Ok(self.sessions.session(sid)?.chain.blocks())
    }

    /// 会话链游标（块数 + 链尾内容身份）的只读快照。
    pub fn session_chain_cursor(&self, sid: u64) -> Result<(usize, crate::ChainHash)> {
        let s = self.sessions.session(sid)?;
        Ok((s.chain.blocks(), s.chain.tail()))
    }

    /// 会话 id 列表（只读遍历入口；顺序不作语义保证）。
    pub fn session_ids(&self) -> Vec<u64> {
        self.sessions.iter().map(|s| s.id).collect()
    }

    /// 会话 token 账（只读）。
    pub(crate) fn session_tokens(&self, sid: u64) -> Result<&[u32]> {
        Ok(&self.sessions.session(sid)?.tokens)
    }

    /// 会话逐 token m-RoPE 位置账（只读；与 token 账同长）。
    pub(crate) fn session_positions(&self, sid: u64) -> Result<&[[i32; 3]]> {
        Ok(&self.sessions.session(sid)?.positions)
    }

    /// 会话物理块链（只读；逻辑块序 → 物理块 id）。
    pub(crate) fn session_block_table(&self, sid: u64) -> Result<&[u32]> {
        Ok(&self.sessions.session(sid)?.block_table)
    }

    /// 会话逐块内容身份（只读；与完整块数对齐）。
    pub(crate) fn session_block_hashes(&self, sid: u64) -> Result<&[crate::ChainHash]> {
        Ok(&self.sessions.session(sid)?.block_hashes)
    }

    /// 会话图像段账（只读）。
    pub(crate) fn session_img_spans(&self, sid: u64) -> Result<&[ImgSpan]> {
        Ok(&self.sessions.session(sid)?.img_spans)
    }

    /// 会话 pad 区间账（只读；升序，padded 坐标）。
    pub(crate) fn session_pads(&self, sid: u64) -> Result<&[(usize, usize)]> {
        Ok(&self.sessions.session(sid)?.pads)
    }

    /// 会话持久快照布局点（只读；升序，页对齐 token offset）。
    pub(crate) fn session_msg_snaps(&self, sid: u64) -> Result<&[usize]> {
        Ok(&self.sessions.session(sid)?.msg_snaps)
    }

    /// 会话持久快照键（只读；与 `session_msg_snaps` 同序）。
    pub(crate) fn session_msg_snap_keys(&self, sid: u64) -> Result<&[Option<crate::SnapKey>]> {
        Ok(&self.sessions.session(sid)?.msg_snap_keys)
    }

    /// 会话持久快照角色（只读；与 `session_msg_snaps` 同序）。
    pub fn session_msg_snap_roles(&self, sid: u64) -> Result<&[crate::SnapRole]> {
        Ok(&self.sessions.session(sid)?.msg_snap_roles)
    }

    /// 会话尾锚点 token offset（只读）。
    pub(crate) fn session_tail_at(&self, sid: u64) -> Result<Option<usize>> {
        Ok(self.sessions.session(sid)?.tail_at)
    }

    /// 会话尾锚点快照键（只读）。
    pub fn session_tail_snap(&self, sid: u64) -> Result<Option<crate::SnapKey>> {
        Ok(self.sessions.session(sid)?.tail_snap)
    }

    /// 会话尾锚点（offset + 键；只读；任一缺失 = None）。
    pub fn session_tail(&self, sid: u64) -> Result<Option<(usize, crate::SnapKey)>> {
        let s = self.sessions.session(sid)?;
        Ok(s.tail_at.zip(s.tail_snap))
    }

    /// 会话当前最大绝对位置（只读）。
    pub(crate) fn session_max_pos(&self, sid: u64) -> Result<i32> {
        Ok(self.sessions.session(sid)?.max_pos)
    }

    /// 会话 LRU 触达时间（只读；越小越老）。
    pub(crate) fn session_last_use(&self, sid: u64) -> Result<u64> {
        Ok(self.sessions.session(sid)?.last_use)
    }

    /// 会话 MTP 草稿链块表（只读）。
    pub fn session_mtp_block_table(&self, sid: u64) -> Result<&[u32]> {
        Ok(&self.sessions.session(sid)?.mtp_block_table)
    }

    /// 会话 MTP 草稿链借来的前缀页数（只读）。
    pub fn session_mtp_inherited_pages(&self, sid: u64) -> Result<usize> {
        Ok(self.sessions.session(sid)?.mtp_inherited_pages)
    }

    /// 会话历史守卫（只读；`guard` 语义留在 store）。
    pub fn session_guard(&self, sid: u64, prompt: &[u32]) -> Result<bool> {
        Ok(self.sessions.session(sid)?.guard(prompt))
    }

    /// 会话首个分叉位置（只读诊断）。
    pub fn session_first_divergence(&self, sid: u64, prompt: &[u32]) -> Result<Option<usize>> {
        Ok(self.sessions.session(sid)?.first_divergence(prompt))
    }

    /// **旧会话整链命中**（image-gap 专用）：把会话 `block_hashes[..old_blocks]`
    /// 逐块映射成载体槽表；`Host`/`Disk` 留 `None` 交给回灌，缺块/会话不在账
    /// 返回 `None`（调用方回退普通前缀或重算）。
    pub fn full_session_chain_hit(
        &self,
        session: u64,
        old_blocks: usize,
    ) -> Result<Option<crate::ChainHit>> {
        let Some(s) = self.sessions.get(session) else {
            return Ok(None);
        };
        if s.block_hashes.len() < old_blocks {
            owl_shared::log_warn!(
                "img-evict",
                "full-chain 不足:session={session:#x} old_blocks={old_blocks} block_hashes={} ⇒ None",
                s.block_hashes.len()
            );
            return Ok(None);
        }
        let hashes = &s.block_hashes[..old_blocks];
        let Some(slots) = full_chain_slots(session, hashes, |h| self.core.carrier_of(h))? else {
            return Ok(None);
        };
        Ok(Some(crate::ChainHit {
            matched_blocks: old_blocks,
            slots,
            hashes: hashes.to_vec(),
        }))
    }

    /// **按新 prompt 重算链身份**（image leave-gap 专用）。
    ///
    /// 从 `prefix_pages` 个旧链身份（`prefix_tail` = 其尾哈希）起步，对
    /// `recompute` 范围内每一页按 `prompt_ids` / 逐块 `tags` 推进身份链；
    /// 返回按页号升序的新身份。范围必须从 `prefix_pages` 起且不越过 prompt。
    pub fn recompute_chain_hashes(
        &self,
        prefix_pages: usize,
        prefix_tail: crate::ChainHash,
        page: usize,
        prompt_ids: &[u32],
        tags: &[crate::BlockTag],
        recompute: std::ops::Range<usize>,
    ) -> crate::StoreResult<Vec<crate::ChainHash>> {
        if page == 0
            || recompute.start != prefix_pages
            || recompute.start > recompute.end
            || recompute.end.saturating_mul(page) > prompt_ids.len()
        {
            return Err(crate::StoreError::Invariant(format!(
                "recompute_chain_hashes: 非法范围 prefix={prefix_pages} range={recompute:?} page={page} tokens={}",
                prompt_ids.len()
            )));
        }
        let mut cur = crate::kv::ChainCursor::new();
        if prefix_pages > 0 {
            cur.seed(prefix_pages, prefix_tail);
        }
        let mut out = Vec::with_capacity(recompute.end - recompute.start);
        for idx in recompute {
            let lo = idx * page;
            let h = cur
                .advance(
                    page,
                    &prompt_ids[lo..lo + page],
                    idx + 1,
                    tags.get(idx..).unwrap_or(&[]),
                )
                .ok_or_else(|| {
                    crate::StoreError::Invariant(format!(
                        "recompute_chain_hashes: 游标推进失败(idx={idx}, page={page}, tokens={})",
                        prompt_ids.len()
                    ))
                })?;
            out.push(h);
        }
        Ok(out)
    }

    /// 同会话本地链命中（只读；身份账不齐 = None）。
    pub fn session_local_chain_hit(
        &self,
        sid: u64,
        page: usize,
        max_tokens: usize,
    ) -> Result<Option<crate::ChainHit>> {
        Ok(self
            .sessions
            .session(sid)?
            .local_chain_hit(page, max_tokens))
    }

    /// **快照边界：推进链游标 + 在飞增量登记一次收口**。
    ///
    /// `active_turn` = `Some((prompt_len, rope_gap))`；`prefix_cache` = 配置门。
    /// 发布判据（`feed <= prompt_len`、image-gap 新尾、`local_chain` 释放后新尾）
    /// 全部留在 store，engine 不再拆读会话账后自己拼条件。
    #[allow(clippy::too_many_arguments)]
    pub fn advance_snap_boundary(
        &mut self,
        sid: u64,
        page: usize,
        fed: usize,
        full_blocks: usize,
        seg: &[u32],
        tags: &[crate::BlockTag],
        prefix_cache: bool,
        active_turn: Option<(usize, bool)>,
    ) -> Result<SnapBoundaryAdvance> {
        let (start, prompt_boundary, local_chain, block_table) = {
            let s = self.sessions.session(sid)?;
            (
                s.chain.blocks(),
                s.prompt_boundary,
                s.local_chain,
                s.block_table.clone(),
            )
        };
        let adv = self.advance_session_chain(sid, page, seg, full_blocks, tags)?;
        let publish = prefix_cache
            && active_turn
                .map(|(prompt_len, rope_gap)| {
                    fed <= prompt_len && (!rope_gap || fed > prompt_boundary)
                })
                .unwrap_or(false)
            && (!local_chain || fed > prompt_boundary);
        let mut chain_inc = None;
        if publish {
            let mut blk_slices: Vec<(&[u32], u32)> = Vec::new();
            let mut inc_tags: Vec<crate::BlockTag> = Vec::new();
            for (_, blk) in adv.per_block.iter() {
                let slot = block_table.get(*blk).copied().unwrap_or(u32::MAX);
                if crate::KvBlockStore::is_host_placeholder(slot) {
                    continue;
                }
                let lo = (*blk - start) * page;
                blk_slices.push((&seg[lo..lo + page], slot));
                inc_tags.push(tags.get(*blk).copied().unwrap_or(0));
            }
            if !blk_slices.is_empty() {
                let up = self.register_chain_inc_tagged(adv.parent0, &blk_slices, &inc_tags)?;
                self.set_owner(sid, &up.inserted);
                chain_inc = Some((up.inserted.len(), up.evicted.len()));
            }
        }
        Ok(SnapBoundaryAdvance {
            key: adv.key,
            per_block: adv.per_block,
            block_table,
            chain_inc,
        })
    }

    /// **用会话自己的 token 账 + 调用方给的块指纹做前缀命中**。
    pub fn match_session_prefix_tagged(
        &mut self,
        sid: u64,
        tags: &[crate::BlockTag],
    ) -> Result<(crate::ChainHit, crate::RecallHit)> {
        let s = self.sessions.get(sid).ok_or_else(|| {
            owl_iface::contract::ModelError::EngineInvariant {
                what: format!("match_session_prefix_tagged: 会话 {sid} 不在账"),
            }
        })?;
        self.core
            .match_prefix_tagged(&s.tokens, tags)
            .map_err(Into::into)
    }

    /// **尾删会话账 + KV 树**（唯一入口）。
    ///
    /// `tail` = 删除前链尾身份；`drop_blocks` 由本函数按
    /// `tokens.len()/page − keep_tokens/page` 计算，调用方不再自己拼
    /// `prune_branch + truncate_prefix` 两套账。返回实际删掉的尾块数。
    /// `tail=None` 且确有尾块 = 结构错，响亮拒。
    pub fn truncate_session_tail(
        &mut self,
        sid: u64,
        keep_tokens: usize,
        page: usize,
        tail: Option<crate::ChainHash>,
    ) -> Result<usize> {
        let s = self.sessions.session(sid)?;
        if page == 0 || !keep_tokens.is_multiple_of(page) {
            return Err(ModelError::EngineInvariant {
                what: format!(
                    "truncate_session_tail: keep_tokens {keep_tokens} 非页对齐(page={page}, session={sid})"
                ),
            });
        }
        if keep_tokens > s.tokens.len() || keep_tokens > s.positions.len() {
            return Err(ModelError::EngineInvariant {
                what: format!(
                    "truncate_session_tail: keep_tokens {keep_tokens} 超出账 len(tokens)={} len(pos)={}（session={sid}）",
                    s.tokens.len(),
                    s.positions.len()
                ),
            });
        }
        let full_blocks = s.tokens.len() / page;
        // 截尾点不得落在图像段内部（同 `AgentSession::truncate_prefix`）。
        let safe_keep = (clamp_prefix_outside_images(&s.img_spans, &s.pads, keep_tokens)
            / page)
            .saturating_mul(page)
            .min(keep_tokens);
        if safe_keep != keep_tokens {
            owl_shared::log_debug!(
                "session",
                "截尾切点落在图像段内:session={sid} {keep_tokens}→{safe_keep}（避免半张图残留在 token 账）"
            );
        }
        let keep_blocks = safe_keep / page;
        let keep_tokens = safe_keep;
        let want_drop = full_blocks.saturating_sub(keep_blocks);
        if want_drop == 0 {
            return Ok(0);
        }
        let tail = tail.ok_or_else(|| ModelError::EngineInvariant {
            what: format!(
                "truncate_session_tail: session={sid} 有 {want_drop} 个尾块但无 tail 身份"
            ),
        })?;
        let dropped = self.core.kv_blocks.prune_branch(tail, want_drop)?;
        if dropped == 0 {
            return Ok(0);
        }
        // **只按树实际丢掉的块截会话账**：prune 可能因共享引用少丢，
        // 会话账不能越过树先截（否则账/链错位）。
        let actual_keep =
            keep_tokens.saturating_add(want_drop.saturating_sub(dropped).saturating_mul(page));
        self.sessions
            .session_mut(sid)?
            .truncate_prefix(actual_keep, page)?;
        Ok(dropped)
    }

    /// **消费本 turn 的 Grant 增长会话块表**（sessions + core 同屋借用）。
    /// engine 只报 turn；Grant id 由 store 账内解析。返回增长后的块表长度。
    pub fn ensure_for_len(&mut self, sid: u64, turn: u64, target: usize) -> Result<usize> {
        let s = self.sessions.session_mut(sid)?;
        self.core
            .ensure_for_turn_len(turn, &mut s.block_table, target)?;
        Ok(s.block_table.len())
    }

    /// **MoE 专家账初始化**（boot；engine 建完 bank 后如实上报）。
    ///
    /// 几何由实测事实给出（层数 / 每层 E / 显存槽 K / 单专家字节）；
    /// `placement[l]` = 该层槽 i 上的专家。账本供 MoE 审计对账使用。
    pub fn moe_init(
        &mut self,
        layers: usize,
        experts: usize,
        slots: usize,
        expert_bytes: usize,
        placement: &[Vec<u32>],
    ) -> Result<crate::moe::MoeCensus> {
        let geom = crate::moe::MoeGeom {
            layers,
            experts,
            slots,
            expert_bytes,
        };
        let mut m = crate::moe::MoeResidency::new(geom)?;
        if placement.len() != geom.layers {
            return Err(ModelError::EngineInvariant {
                what: format!(
                    "MoE 账: 放置表 {} 层 ≠ 几何 {} 层",
                    placement.len(),
                    geom.layers
                ),
            });
        }
        for (l, row) in placement.iter().enumerate() {
            m.admit(l, row)?;
        }
        let c = m.census();
        self.moe = Some(m);
        Ok(c)
    }

    /// **开审计**（boot 一次；`cap` = 环形缓冲条数）。
    pub fn moe_audit_open(&mut self, cap: usize) {
        let Some(m) = self.moe.as_ref() else { return };
        self.moe_audit = Some(crate::moe::audit::MoeAudit::new(m.geom(), cap));
    }

    /// 喂一次采样（engine 从 host-mapped `stat` 读出来；**零 D2H**）。
    ///
    /// `evict_ring` = 内核事件环原字 `(step, in_expert, out_expert,
    /// out_lastuse, kind)`；`kind` 字面值 0/1/2 = 空闲槽改嫁 / LRU / 多波覆盖，
    /// 其它值按未知种类保留（不静默归并）。
    #[allow(clippy::too_many_arguments)]
    pub fn moe_audit_record(
        &mut self,
        turn: u64,
        step: u64,
        layer: usize,
        miss: u32,
        hot: &[u32],
        evict_total: u32,
        evict_ring: &[(u32, u32, u32, u32, u32)],
    ) {
        let Some(a) = self.moe_audit.as_mut() else {
            return;
        };
        let ring = evict_ring
            .iter()
            .map(|&(step, in_expert, out_expert, out_lastuse, word)| {
                crate::moe::audit::MoeMove {
                    step,
                    in_expert,
                    out_expert,
                    out_lastuse,
                    kind: crate::moe::audit::MoeMoveKind::from_word(word),
                }
            })
            .collect();
        a.record(crate::moe::audit::MoeAuditSample {
            turn,
            step,
            layer,
            miss,
            hot: hot.to_vec(),
            evict_total,
            evict_ring: ring,
        });
    }

    /// 摘要 + 判定一行（审计面唯一出口）。
    pub fn moe_audit_report(&self) -> Option<String> {
        let a = self.moe_audit.as_ref()?;
        let c = self.moe.as_ref()?.census();
        let v = a.verdict(&c);
        Some(format!(
            "{} ‖ 判定: 账在显存 {} 个 / 槽占用 {} 个 ⇒ {} ; 越界 {} ; 换页异常 {} ; 热度面 {}",
            a.summary(),
            v.ledger_device,
            v.ledger_slots_used,
            if v.ledger_consistent {
                "自洽"
            } else {
                "**不自洽**"
            },
            v.out_of_range,
            v.malformed,
            if v.hotspots_seen {
                "有"
            } else {
                "无（本档 plan 核不下发，不追热度）"
            },
        ))
    }

    /// **最热专家一行**（跨层 top-N；无热度时**说出原因**）。
    pub fn moe_audit_hot(&self, n: usize) -> Option<String> {
        self.moe_audit.as_ref().map(|a| a.hottest_text(n))
    }

    /// 最近 `n` 条换页事件（审计"它怎么动的"；一条一行）。
    pub fn moe_audit_recent(&self, n: usize) -> Vec<String> {
        self.moe_audit
            .as_ref()
            .map(|a| a.recent_moves_text(n))
            .unwrap_or_default()
    }

    /// boot 构造（target 块账域 + MTP 块账房；几何随池）。前缀缓存
    /// 只挂 target 链(容量 = 池半);MTP 链无前缀缓存,非 mtp 模式
    /// 0 块 —— 误用 = 结构化报错(池耗尽语义)。
    ///
    /// `inputs`/`policy` = 准入预算与姿态(engine 在池/图落位后实测组装;
    /// 见 `EngineBuilder::run`)。装配失败 = **启动失败**(A5.1:没有数字不跑)。
    pub fn new(
        plan: BankPlan,
        inputs: crate::BudgetInputs,
        gdn_slots: usize,
        admission_on_full: owl_shared::config::AdmissionOnFullCfg,
        target_layout: PoolLayout,
        mtp_layout: Option<PoolLayout>,
        ledger: crate::SharedLedger,
    ) -> Result<Self> {
        check_stage_accounting(&plan)?;
        let on_full = match admission_on_full {
            owl_shared::config::AdmissionOnFullCfg::Reject => crate::QueuePolicy::Reject,
            owl_shared::config::AdmissionOnFullCfg::Queue { max_wait_ms } => {
                crate::QueuePolicy::Queue { max_wait_ms }
            }
        };
        let policy = crate::AdmissionPolicy::new(gdn_slots.max(1), on_full);
        // **缓存容量 = 整池**(2026-10-22 用户令:删 `prefix_cache_share`)。
        // 前缀缓存可以持有全部设备页 + 宿主槽;新请求进来时按
        // `KvStore::ensure_for_len` 逐出设备叶 → 宿主,宿主不够再走磁盘。
        let cache = if plan.paged && plan.prefix_cache {
            crate::CachePolicy::Share { permille: 1000 }
        } else {
            crate::CachePolicy::Off
        };
        let mut core = StoreCore::open_world(
            inputs,
            policy,
            KvBlockConfig {
                slots: plan.nb,
                block_tokens: plan.page,
                block_bytes: plan.block_bytes,
                cache,
                host_bytes: plan.host_bytes,
                class: BlockClass::KvPage,
                label: "target",
            },
            ledger,
            plan.world.max(1),
        )?;
        core.kv_blocks.attach_pool(target_layout)?;
        let mtp_ring = plan.mtp_ring;
        let mut mtp_blocks = KvBlockStore::open(KvBlockConfig {
            slots: if plan.mtp && !mtp_ring { plan.nb } else { 0 },
            block_tokens: plan.page,
            block_bytes: if plan.mtp && !mtp_ring {
                plan.mtp_block_bytes
            } else {
                1
            },
            cache: crate::CachePolicy::Off,
            host_bytes: 0,
            class: BlockClass::KvPage,
            label: "mtp",
        })?;
        if !mtp_ring {
            if let Some(l) = mtp_layout {
                mtp_blocks.attach_pool(l)?;
            }
        }
        Ok(Self {
            sessions: SessionStore::new(mtp_blocks, mtp_ring, plan.mtp_reuse),
            core,
            paged: plan.paged,
            prefix_reuse: plan.prefix_cache,
            moe: None,
            moe_audit: None,
            turn_gate: turn_gate::TurnGateState::default(),
            admission_geometry: None,
        })
    }

    // （KV 块账房的复合口做成**自由函数**:借用只落在 `&mut KvStore` 那一个字段上
    //   —— 调用点多处仍持 `&mut AgentSession`(会话表另行借出),方法口会整借
    //   bank 而冲突;自由函数与"字段不相交"的借用形状对齐。）

    /// 取或建(S2b 后**无逐出**):会话不再占 GDN 行 ⇒ 没有"格耗尽"这条路。
    /// 历史资源的回收由**缓存面 LRU + 宿主预算**负责(§2.3 目标形态);
    /// 会话表本身只存元数据(µs 级)。
    pub fn get_or_create(&mut self, id: Option<u64>) -> Result<u64> {
        self.sessions.get_or_create(id).map(|(id, _)| id)
    }

    /// 显式关会话(客户端声明不再续;账本清票,双链归还账房 ——
    /// 与 evict/burn 三路径同构;2026-10-15 结案拆分时挂的 FIXME:
    /// 原只还 target 链漏 MTP 页,mtp 模式下显式 close = 页池泄漏)。
    pub fn close(&mut self, id: u64) -> Result<()> {
        self.release_session_chains(id)?;
        self.sessions.close(id)?;
        // **快照归属随会话一起收口**：否则 LRU 淘汰/临时会话烧毁后，
        // 快照仍记在已不存在的 session 名下（id 复用时会串到新会话）。
        self.detach_session_snaps(id);
        Ok(())
    }

    /// 会话关闭后的快照归属释放（幂等；无快照 = 0）。
    fn detach_session_snaps(&mut self, id: u64) {
        let detached = self.core.snapshot.state.detach_session(id);
        if detached > 0 {
            owl_shared::metrics::with_metrics_store(|m| {
                m.counter_add("snap.session.detached", detached as u64, file!(), line!());
            });
        }
    }

    /// 单会话双链归还(target 链 + MTP 链;逐出/关闭/烧毁共用的
    /// 复合操作 —— 链归还必须与账本操作同屋,防单边清理)。
    /// 归还失败(槽引用账不平)**不许静默**:记 warn 再抛(律 #1)。
    pub fn release_session_chains(&mut self, id: u64) -> Result<()> {
        // 先摘表(借用随块结束),再归还 —— 归还口是 self 的方法(账房自肃)
        let mut table = Vec::new();
        let mut mtp_table = Vec::new();
        if let Some(s) = self.sessions.get_mut(id) {
            table = std::mem::take(&mut s.block_table);
            mtp_table = std::mem::take(&mut s.mtp_block_table);
        }
        // **两条链都尝试**：target 失败不许截断 MTP 归还；失败时把未动的表
        // 放回会话，保证下次 close/burn 还能重试（release_table 已做全量校验，
        // 失败时表内容不变）。
        let target = self
            .core
            .kv_blocks
            .release_table(&mut table)
            .map_err(ModelError::from);
        if target.is_err() {
            if let Some(s) = self.sessions.get_mut(id) {
                s.block_table = table;
            }
        }
        let mtp = self.release_mtp_table(&mut mtp_table);
        if mtp.is_err() {
            if let Some(s) = self.sessions.get_mut(id) {
                s.mtp_block_table = mtp_table;
            }
        }
        match (target, mtp) {
            (Ok(()), Ok(())) => Ok(()),
            (Err(e), Ok(())) | (Ok(()), Err(e)) => Err(e),
            (Err(a), Err(b)) => Err(ModelError::EngineInvariant {
                what: format!("双链归还均失败: target={a}; mtp={b}"),
            }),
        }
    }

    /// **段边界池账同步**（S3b §23.2；2026-11-15 自 engine 下沉）。
    ///
    /// 真源 = KV 块账房报告的设备驻留字节 + 活跃 turn 的块表（按槽号去重）。
    /// 恒等式：`reserved(唯一活跃实占) + session_held + cache = 池实占`。
    /// 共享前缀出现在多个 turn 的块表里时，保留面只计一次。
    ///
    /// `active` = `(turn, session)` 列表；store 直接读自己的会话账，不再由
    /// 引擎在外部拼 slots（session 感知落在同屋）。
    pub fn sync_pool_account(&mut self, active: &[(u64, u64)]) -> Result<()> {
        let block_bytes = self.core.kv_blocks.slot_bytes();
        let occupied = self.core.kv_blocks.occupied_bytes();
        let movable = self.core.kv_blocks.movable_bytes();

        // **先全量预检，再写账**：缺会话/缺 turn/槽宽漂移必须在任何
        // `set_*` 之前拒绝，否则前面的 turn 已改、后面的没改，准入账半态。
        if block_bytes == 0 {
            return Err(ModelError::EngineInvariant {
                what: "sync_pool_account: block_bytes = 0".into(),
            });
        }
        let known_width = self.core.gate.admission.slot_bytes();
        if known_width != 0 && known_width != block_bytes {
            return Err(ModelError::EngineInvariant {
                what: format!("sync_pool_account: 槽宽漂移 {known_width} ≠ {block_bytes}"),
            });
        }
        let mut per_turn: Vec<(u64, Vec<u32>)> = Vec::with_capacity(active.len());
        for (turn, session) in active {
            let s = self
                .sessions
                .get(*session)
                .ok_or_else(|| ModelError::EngineInvariant {
                    what: format!("sync_pool_account: 活跃 turn {turn} 的会话 {session} 不在账"),
                })?;
            if !self.core.gate.admission.has_active(*turn) {
                return Err(ModelError::EngineInvariant {
                    what: format!("sync_pool_account: 活跃 turn {turn} 不在准入账"),
                });
            }
            let slots: Vec<u32> = s
                .block_table
                .iter()
                .copied()
                .filter(|b| !crate::KvBlockStore::is_host_placeholder(*b))
                .collect();
            per_turn.push((*turn, slots));
        }

        for (turn, slots) in &per_turn {
            self.core
                .gate
                .admission
                .set_active_slots(*turn, slots.iter().copied(), block_bytes)?;
        }
        self.core.gate.admission.set_cache_bytes(movable);
        let held = self.core.gate.admission.reserved_bytes();
        let accounted = movable.saturating_add(held);
        if accounted > occupied {
            return Err(ModelError::EngineInvariant {
                what: format!(
                    "sync_pool_account: 账不闭合 occupied={occupied} < movable={movable} + held={held}"
                ),
            });
        }
        self.core
            .gate
            .admission
            .set_session_held(occupied - accounted);
        Ok(())
    }

    /// **turn 末释放设备表**（2026-11-15 自 engine 下沉）。
    ///
    /// 表出账归还（引用减一）；**历史 `tokens` 保留**，turn 执行态的
    /// 驻留前缀由 `ActiveTurn.cached_start` 持有。不在 turn 之间保留任何
    /// `block_table`；所有块回到 store 缓存面，下一轮按内容命中。
    pub fn release_turn_table(&mut self, session_id: u64) -> Result<()> {
        let mut table = Vec::new();
        // **临时会话的草稿链也在这里还**（2026-12-13）：
        // 草稿链（`mtp_block_table`）跨 turn 保留只对"还会有下一轮"的会话有意义；
        // 客户端没给会话 id 的请求不会再有下一轮，留着它 = 单链容量的 MTP 页池
        // 被一条条死链吃干（实测 3 个 ~2k turn 后每个请求都 `mtp 链:KV 块池
        // 纯分配不足`）。target 链仍照旧交缓存面（内容身份可跨请求命中）。
        let mut mtp_table = Vec::new();
        let mut ephemeral = false;
        if let Some(s) = self.sessions.get_mut(session_id) {
            table = std::mem::take(&mut s.block_table);
            // `block_hashes` 保留到下一次复用：它是 session-local
            // 前缀命中的加速账，不持有设备槽，也不参与准入保护面。
            s.chain.reset();
            s.local_chain = false;
            // 归还判据 = **本会话不会被再用**：临时会话（客户端没给 id）
            // 且内容身份复用关着。开着 prefix_cache 时空闲会话可能被
            // `match_idle_session` 按内容重新捡起 ⇒ 草稿链要留着（续写质量）；
            // 那种档位下的容量问题由准入侧 `reserve_mtp_chain` 兜（腾位/响亮拒）。
            if s.ephemeral && !self.prefix_reuse {
                ephemeral = true;
                mtp_table = std::mem::take(&mut s.mtp_block_table);
            }
        }
        if let Err(e) = self.core.kv_blocks.release_table(&mut table) {
            // 失败时把未动的表放回会话（下次 close/burn 还能重试）—— 与
            // `release_session_chains` 同律，且**不许**顺手丢掉已经摘下的 MTP 表。
            if let Some(s) = self.sessions.get_mut(session_id) {
                s.block_table = table;
                if ephemeral {
                    s.mtp_block_table = mtp_table;
                }
            }
            return Err(e.into());
        }
        if ephemeral {
            if let Err(e) = self.release_mtp_table(&mut mtp_table) {
                if let Some(s) = self.sessions.get_mut(session_id) {
                    s.mtp_block_table = mtp_table;
                }
                return Err(e);
            }
        }
        Ok(())
    }

    // **会话表软上限已退休**（2026-11-16 用户裁决：会话数不设上限 ——
    // 常驻成本 = 元数据 + 可驱逐资产，上限由池 + host/disk 预算 + 淘汰机制给；
    // 硬约束只有"同时推进" = `store.gdn.gdn_slots`）。原 `enforce_session_cap` 删除。

    /// MTP 链归还:线性档走KV 块账房;ring 档只清表(页池固定,不归槽)。
    fn release_mtp_table(&mut self, table: &mut Vec<u32>) -> Result<()> {
        self.sessions.mtp_release_table(table)?;
        Ok(())
    }

    /// **会话重建前置**（`plan_fresh` / 位置压实共用）：双链归还 + 账本
    /// rebase。复合操作必须与 bank 同屋 —— engine 不再自己拆 `sessions`
    /// 与 `mtp_blocks` 后逐项归还（拆开就是单边泄漏的入口）。
    ///
    /// 归还失败时 `release_session_chains` 会把未归还的表放回会话，
    /// 本函数不 rebase、原样上抛；下一次 close/重建仍可重试。
    pub fn reset_session_for_rebuild(&mut self, id: u64) -> Result<()> {
        self.release_session_chains(id)?;
        let old = self.sessions.take(id)?;
        self.sessions.put(old.rebase())?;
        // 旧链快照降为无主（内容不在这里物理删）。
        let detached = self.core.snapshot.state.detach_session(id);
        if detached > 0 {
            owl_shared::log_debug!(
                "snap",
                "会话重建摘快照 holder: session={id:#x} n={detached}"
            );
        }
        Ok(())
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
        indices: &[crate::tier::disk::index::ChainIndex],
        stamps: &[u64],
    ) -> crate::StoreResult<(usize, usize)> {
        if indices.len() != stamps.len() {
            return Err(crate::StoreError::Invariant(format!(
                "boot 会话重建:索引 {} 条 ≠ stamp {} 条",
                indices.len(),
                stamps.len()
            )));
        }
        let page = self.core.kv_blocks.block_tokens().max(1);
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
                parent = crate::ChainHash::hash_block(parent, block, tag);
                // 内容树 adopt 后的连续前缀；遇到洞即停（盘上截断语义）。
                if self.core.carrier_of(parent).is_err() {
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
            self.core.kv_blocks.set_owner(id, &keys);
            restored += 1;
        }
        Ok((restored, skipped))
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod bank_tests;
