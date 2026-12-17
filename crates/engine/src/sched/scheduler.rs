//! 调度决策词汇 + 决策逻辑(S0,2026-09-30 调度层铺开立项施工;
//! 2026-10-01 拆分:`schedule()` 自 engine.rs 收编至此,决策词汇与
//! 决策逻辑同屋)。
//!
//! **决策/执行分离**(对标 vLLM v1 `Scheduler::schedule() → SchedulerOutput`):
//! - **决策**([`Engine::schedule`],本模块):只动主机侧账
//!   (队列/会话账/块账房/活跃 turn),**零设备 IO**,同步可单测 ——
//!   输出 = 本 pump 步的完整计划;
//! - **执行**(exec.rs async 面):设备侧照办(reset/快照恢复/write_bt/
//!   prefill chunk/decode step/采样),无决策权。
//!
//! ≤8 并发收缩口径(需求 §二):无抢占、无优先级、无换出 ——
//! continuous batching 值得搬的只有档位拼批(S3)。

#![allow(clippy::needless_range_loop)] // 页/维度序循环：下标同时是坐标，zip 会藏住对应关系
use owl_iface::contract::{DeviceClient, ModelError};

use crate::running::Engine;

/// 待回灌块的**占位槽号**(只活在 schedule → execute_begin 之间;执行器在
/// `write_bt` 之前必须把全部占位替换成真槽 —— 否则写进设备的就是坏块表)。
pub(crate) const PENDING_LOAD_PLACEHOLDER: u32 = owl_store::HOST_PLACEHOLDER;

/// **小尾块不再为“块内消息边界”切碎的最小剩余 token 数**（2026-11-13）。
///
/// 只节流**消息边界**切分：agent append 的 82 tok 尾巴里常含 2~3 个消息
/// 边界，逐边界切会把一个块打碎成 3~4 个固定税块。
///
/// ⚠️ **页对齐不在此列**（2026-11-15 用户裁决：客户端每一次请求都必须
/// 落一张页对齐快照）。末段一律切到最后一个整页边界；<page 的残余单独
/// 成块（它不产生快照，但会让“下一轮复用面 = 上一页边界”）。
const MSG_SPLIT_MIN_REMAINING: usize = 1024;

/// **有界小尾巴**：已有前缀的追加 ≤ 这么多页时不为页对齐多切一块
/// （2026-11-26，agent 追问 TTFT）。上限必须小 —— 跳过的只是本轮快照，
/// 下一轮从旧页边界复用，最多重算这么多 token；累计超过即恢复
/// “每请求落页对齐快照”。
const SMALL_TAIL_ALIGN_SKIP_PAGES: usize = 4;

/// 尾块合并的**档位安全上限**：128 只给 1024 块档（3080 现役；1024+128
/// 的激活工作区仍在 20G 稳定线内）。2048 档继续 0 —— 2048+512 会贴 OOM 边，
/// 不拿 3090/大块档做未经复测的越界。
pub(crate) fn prefill_tail_merge_for(chunk_cfg: usize) -> usize {
    if chunk_cfg <= 1024 {
        crate::engine::PREFILL_TAIL_MERGE
    } else {
        0
    }
}

type Result<T> = std::result::Result<T, ModelError>;

/// **把会话的整链身份映射成 carrier 槽表**（image leave-gap 专用）。
///
/// `block_hashes` 是历史身份快照，块可能已被淘汰 / 重启丢账：
/// - 缺块（`Unknown`）= **cache miss**，返回 `None` 让调用方回退普通前缀
///   复用或 fresh 重算 —— 绝不把“缓存没命中”升级成 turn 失败；
/// - `Host` / `Disk` 都是可回灌载体（`store_load` 先盘→宿主再上设备），
///   槽位留 `None`，由 `pending_loads` 在 begin 统一召回。
fn full_chain_slots(
    session: u64,
    hashes: &[owl_store::ChainHash],
    mut carrier: impl FnMut(owl_store::ChainHash) -> owl_store::StoreResult<owl_store::Carrier>,
) -> Result<Option<Vec<Option<u32>>>> {
    let mut slots: Vec<Option<u32>> = Vec::with_capacity(hashes.len());
    for (i, h) in hashes.iter().enumerate() {
        match carrier(*h) {
            Ok(owl_store::Carrier::Device(slot)) => slots.push(Some(slot)),
            Ok(owl_store::Carrier::Host) | Ok(owl_store::Carrier::Disk) => slots.push(None),
            Err(owl_store::StoreError::Unknown(_)) => {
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

/// **合批候选**（本拍可批的一路）。
///
/// - `idx` = `turns.active` 下标（`spec_row_of` 的入参）；
/// - `fed` = 已喂 token 数（挑选序 = **最少推进优先**，无状态轮转）；
/// - `turn` = 稳定 id（`fed` 相同时的次序键，避免同批反复挑同几路）。
struct BatchReady {
    idx: usize,
    fed: usize,
    turn: u64,
}

/// **准入 plan 的生产结果**：只有这三种去向；没有事务对象/中间态。
enum PlannedAdmission {
    /// plan 为 Admit，且状态已按实际值提交。
    Committed(owl_store::AdmissionApplied),
    /// 本拍留队（资源暂时不够/仍在腾位）。
    Queue(String),
    /// 本拍拒收（容量/提交前置失败）；`code` 是服务面 429 的稳定词。
    Reject { code: &'static str, reason: String },
}

/// 一次 pump 的调度决策(执行器照办的完整计划)
// 结构性豁免(2026-11-02 clippy 清理):枚举变体大小差是**形状事实**(工作单元 vs 标量);装箱会把热路径变成间接访存
#[allow(clippy::large_enum_variant)]
pub(crate) enum SchedulerOutput {
    /// 队列排空且无活跃(调用方可安全挂起等新提交)
    Idle,
    /// 本步计划(turn 启动可与本步动作同发 —— 保持历史语义:
    /// 开 turn 与首个 chunk/decode 在同一次 pump 完成)
    Step {
        begin: Option<BeginPlan>,
        action: StepAction,
    },
}

/// turn 启动执行指令(缓存复用判定已在决策面定案,事实记入
/// ActiveTurn;执行器只收设备侧动作所需的最小四元组)
pub(crate) struct BeginPlan {
    pub session_id: u64,
    pub gdn_slot: usize,
    /// 前缀命中时 = 快照恢复键(**边界块的内容身份**;物理块号会被回收复用,
    /// 不可作键 —— 见 `owl_store::ChainCursor` 头注);GuardHit/Fresh = None
    pub restore_key: Option<owl_store::SnapKey>,
    /// Fresh(零复用)→ 执行器重置会话 GDN 格;复用路径保持状态原样
    pub reset_gdn: bool,
    /// **待回灌清单**(S3-3b):命中面里内容在宿主层的块 = `(块表下标, 内容身份)`。
    /// 执行器在**段边界**逐块 `store::onload_block` 并把返回的新槽写回块表
    /// (在 `write_bt` 之前)⇒ 决策在 schedule(纯 host),搬运在 exec(段边界)。
    pub pending_loads: Vec<(usize, owl_store::ChainHash)>,
    /// **前缀无感删除的收尾动作**(leave-gap;`None` = 本 turn 没删)。
    /// 只携带盘层快照重挂票与旧链尾释放清单;不转 K、不移动 position。
    pub image_exec: Option<ImageExec>,
    /// **懒回灌的 turn 起点视图种子**(W3;`None` = 本 turn 不需要合成视图)。
    ///
    /// 语义:`plan_prefix_reuse` 只把 **sink + recent 窗** 回灌进设备,其余命中块
    /// 留在会话链上作占位符 ⇒ 执行器必须在**第一个 chunk 之前**立一个视图
    /// (否则 `past_view_of`/`select_view_step` 会退回 dense 链读占位符 = 静默错页)。
    pub lazy_view: Option<LazySeed>,
}

/// **懒回灌起点视图种子**(调度面算好,m 与 `pending_loads` **同一份算式**)。
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct LazySeed {
    /// 保底 sink 块数(链头,永不进视图洞)。
    pub sink_blocks: usize,
    /// 尾部连续留驻的 token 数(= 视图召回点到 `cached_len` 的距离;页对齐)。
    pub recent_tokens: usize,
    /// 复用面 token 数(= 视图召回点之后的"当前位置"起点)。
    pub cached_len: usize,
    /// 视图中**驻留段**的块身份(`sink 块 ++ recent 窗` 同序;驻留校验/探针用)。
    pub blocks: Vec<owl_store::ChainHash>,
}

/// **leave-gap 删除计划的落账包**(不转 K;只摘页 + 位置账保留旧值)。
pub(crate) struct ImageLeaveGap {
    /// 拼接后的会话块表(前缀 ++ 后缀;plan 只带槽号，apply 在 commit 前统一 incref)
    table: Vec<u32>,
    /// 与 `table` 对齐的逐块内容身份(新链;session-local 复用用)
    hashes: Vec<owl_store::ChainHash>,
    /// 删除区间(旧 token 坐标;观测账用)
    a: usize,
    b: usize,
    /// 设备层快照重挂条数(观测账用)
    rekeyed: usize,
    /// 复用面 token 数(= 表长 × 页)
    cached_len: usize,
    /// 拼接边界的链尾身份(新链)
    tail_hash: owl_store::ChainHash,
    /// GDN 恢复键(删除后的边界;设备层已重挂则用新键,否则旧键)
    restore_key: Option<owl_store::SnapKey>,
    /// 盘层快照收尾(重挂;**不做 K 重转**)
    snap_disk: Vec<SnapDiskOp>,
    /// 宿主占位页的段边界回灌清单(逻辑块下标, 内容身份)
    pending_loads: Vec<(usize, owl_store::ChainHash)>,
    /// 旧链尾身份:等宿主回灌完成后再释放引用(不能先丢宿主内容)
    release_chains: Vec<owl_store::ChainHash>,
    /// 旧页号 → 新页号（仅幸存页；`None` = 被删/未复用）。
    new_page_of: Vec<Option<usize>>,
    /// 待 apply 执行的设备/宿主快照重挂票（plan 阶段不改账）。
    snap_rekeys: Vec<ImageSnapRekey>,
    /// 被删/未能重挂的旧快照键：内容已不属于新链，必须整体丢弃。
    drop_keys: Vec<owl_store::SnapKey>,
}

/// plan 阶段算出的设备/宿主快照重挂操作（apply 执行，plan 零副作用）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ImageSnapRekey {
    old: owl_store::SnapKey,
    new: owl_store::SnapKey,
    target: RekeyTarget,
}

/// leave-gap 删除的设备/盘层收尾(不转 K)。
#[derive(Clone, Debug, Default)]
pub(crate) struct ImageExec {
    /// **盘层快照的一次性收尾**(重挂 / 丢弃旧身份)。
    /// 真 I/O 在 `execute_begin` 最前(快照恢复之前)。
    pub snap_disk: Vec<SnapDiskOp>,
    /// 待释放旧链尾身份;`execute_begin` 在宿主回灌之后 drop。
    pub release_chains: Vec<owl_store::ChainHash>,
}

/// 盘层快照的删除收尾动作(决策面出票,执行面照办)。
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum SnapDiskOp {
    /// 同一条快照换边界身份(`rename` 旧文件 → 新路径 + 两本账换键)
    Rekey {
        old: owl_store::SnapKey,
        new: owl_store::SnapKey,
    },
}

/// 快照重挂的**层分派**(纯;门与文档的唯一真源)。
///
/// 分派律(每层只给一条路,不允许两边都算一份):
/// - 设备:账 + 两 rank 槽标记(内容本就在槽上);
/// - 宿主:账 + 驻留内容一起换键(`HostTier::rekey`,零搬运);
/// - 盘:只出票(真 `rename` 在异步段,见 `running::Memory::execute_snap_disk_ops`);
/// - 其余(不在账 / 账说设备但槽上没有)= 不重挂(账不平不许猜)。
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum RekeyTarget {
    Device,
    Host,
    Disk,
    Skip,
}

pub(crate) fn snap_rekey_target(tier: Option<owl_store::Tier>, dev_slot: bool) -> RekeyTarget {
    match tier {
        Some(owl_store::Tier::Gpu) if dev_slot => RekeyTarget::Device,
        Some(owl_store::Tier::Host) => RekeyTarget::Host,
        Some(owl_store::Tier::Disk) => RekeyTarget::Disk,
        _ => RekeyTarget::Skip,
    }
}

/// 本步动作(相位决策;执行器无脑照办)
pub(crate) enum StepAction {
    /// 灌一个 prefill chunk(块式;is_last = 末块,末行采样出首 token)
    Prefill {
        chunk_ids: Vec<u32>,
        /// KV 行基址(增量 turn 从 cached_len 起步)
        base: usize,
        is_last: bool,
    },
    /// decode 单步(host 派生量已备齐 —— 决策面可单测的关键)
    Decode {
        /// frontier token(上一步采样输出;本步是首步时 = 末块采样结果)
        token: u32,
        /// KV 行位(= 活跃 fed;物理槽换算决策面完成)
        pos: usize,
        /// 物理槽(块链换算;legacy = pos)
        kv_slot: u32,
        gdn_slot: usize,
        /// 块链跨页增长 → 执行器重写持久块表(write_bt)
        grew: bool,
    },
    /// 投机轮(E5-M2;spec_depth > 0 时替代 Decode):块 = [anchor,
    /// d1..d_depth],槽位 depth+1 个(pos..pos+depth)
    SpecRound {
        token: u32,
        pos: usize,
        kv_slots: [u32; owl_shared::config::SPEC_VERIFY_ROWS_MAX + 1],
        gdn_slot: usize,
        grew: bool,
        /// 本轮 active depth（自适应档 = d3/d7；图族按它选）
        depth: usize,
    },
    /// **跨会话合批 decode**(B5.1 M1;spec off):每行 = 一个会话的一步。
    /// 执行器一次 T=B 前向 + 逐行采样/事件(每行各自 `TurnEvent`)。
    BatchDecode { rows: Vec<RowSpec> },
    /// **多路 spec verify 合批**(M2):一轮 target verify 覆盖 `rows.len()` 路
    /// (= 已捕获的批宽 W)，之后逐 turn accept/fold/propose。仅无词表切、
    /// 该子集均未降级时发（子集挑法见 `pump` 的批门）。
    BatchSpec { rows: Vec<SpecRow> },
}

/// 合批 spec 的一路准备量（target verify 前）。
#[derive(Debug, Clone, Copy)]
pub(crate) struct SpecRow {
    pub turn: u64,
    pub token: u32,
    pub pos: usize,
    pub gdn_slot: usize,
    pub grew: bool,
    pub depth: usize,
}

/// 合批 decode 的一行(host 派生量已备齐;与单行 `Decode` 同语义)。
#[derive(Debug, Clone, Copy)]
pub(crate) struct RowSpec {
    pub turn: u64,
    pub session_id: u64,
    pub token: u32,
    pub pos: usize,
    pub kv_slot: u32,
    /// 本步可见 KV 长(= pos + 1;批内各行独立)
    pub kv_len: usize,
    pub gdn_slot: usize,
    /// 本步是否跨页(保洁需求面;生产路径不读,**测试**用于"页内不跨页"断言)
    #[allow(dead_code)]
    pub grew: bool,
}

/// **prefill 本步块长**（单源：调度决策与需求驱动保洁 §12.4 同用这一份）。
///
/// `None` = 本步不是 prefill（已说完 prompt，或没有活跃 turn）。
/// 块长 = min(配置块长, 剩余);`max(1)` 保证结尾剩 1 token 也推得动。
///
/// **尾块合并（L4，2026-10-18）**：`tail_merge > 0` 且
/// `剩余 ≤ chunk_cfg + tail_merge` ⇒ 本步**吃完剩余**（块长上限
/// `chunk_cfg + tail_merge`）。动机：每 chunk 有一份与尺寸无关的固定
/// 宿主税（实测 ~250ms：6395 条 alloc/launch/free 往返；**4-token 的
/// 尾块同样是 249ms**，见 `perf-runs/prefill-prof-2026-10-18/REPORT.md` §4）
/// ⇒ `< chunk` 的尾块纯亏。`tail_merge = 0` ⇒ 逐字节旧行为。
///
/// **末段页对齐**(`page = 0` 可关;2026-10-19 前缀复用闭环):块边界快照
/// 只在**页对齐**处拍。与 L4 **只在一处冲突** —— "整个 prompt 落进一个块"
/// 时 L4 会一口吃完(尾端不对齐 ⇒ **一个快照都没有** ⇒ 下一轮全量重算:
/// 实测 83 tok prompt 复用 0 / 12s)。⇒ 判据 = **"至今没有任何对齐边界"**
/// (`!(fed > 0 && fed % page == 0)`):多 chunk 档前面的 chunk 尾本来就对齐
/// (快照已在)⇒ L4 照旧、不多付那 250ms 宿主税;只有单块档切一刀。
///
/// 切点取**最后一个整页边界**(而不是第一个):切出一小步尾巴,但换来
/// "prompt 里最靠后的那个整页"也有快照 ⇒ 下一轮复用面最大
/// (83 tok 档:64+19 ⇒ 复用 64;187 tok 档:160+27 ⇒ 复用 160)。
///
/// ⚠️ **不要加"前段已对齐就不切"的守卫**(2026-10-19 踩过):生产 flavor 的
/// L4 档(`prefill_tail_merge = 1024`)会把"从头对齐的长尾段"合并成**尾端
/// 不对齐**的一大块 —— 前段尾对齐 ≠ 尾段尾对齐。实测该守卫把 1.7k 档的
/// 复用面从 1728 压到 512(最后一个快照退到第一块)。判据只看**尾端**:
/// **末段页对齐的唯一判据**(单源;2026-10-19 审查收口)。
///
/// 对齐的**唯一目的** = 让 prompt 尾部的那个页边界**有 GDN 快照可拍**
/// (前缀复用面);`prefix_cache = false` ⇒ 复用面结构上恒空 ⇒ 对齐只是
/// "白切一刀"(多一个 chunk + 多一份宿主税)⇒ 返回 0 = 不对齐。
///
/// ⚠️ 本函数是**四处调用点的公共输入**(`prefill_step_chunk` 的 `page` 实参):
/// 分块决策(scheduler) / kvmem 准入估算(scheduler) / 池需求估算(running) /
/// 边界预测(phases) —— 曾经各传各的(一处门了、三处没门 ⇒ 估算与真调度
/// 打架),现收成这一处。
pub(crate) fn prefill_align_page(prefix_cache: bool, pool_page: usize) -> usize {
    // 末段页对齐**恒开**（2026-11-16 删键）；仍受 prefix_cache 门控 ——
    // 没有前缀复用时对齐只会多切一刀，没有消费者。
    if prefix_cache {
        pool_page
    } else {
        0
    }
}

/// 旧行为入口（测试用；生产统一走 [`prefill_step_chunk_msg`]）。
#[cfg(test)]
pub(crate) fn prefill_step_chunk(
    fed: usize,
    prompt_len: usize,
    chunk_cfg: usize,
    tail_merge: usize,
    page: usize,
) -> Option<usize> {
    prefill_step_chunk_msg(fed, prompt_len, chunk_cfg, tail_merge, page, &[], &[], 0)
}

/// 同 [`prefill_step_chunk`],但允许在**消息边界页点**提前切块。
///
/// `msg_snaps` = 页对齐的消息边界快照点（升序；由
/// `msg_boundary::message_snap_points` 产出）。本函数只做“取第一个远离
/// `fed` 足够远的点”这一段纯算术；分割符/角色/快照预算都不在这里。
///
/// `hard_snaps` = **必须切到**的硬快照点（升序；可删图锚点，2026-11-13）。
/// 与 `msg_snaps` 的区别：不受 `min_span` 节流 —— 删除发生时，这些点
/// 是唯一能恢复“图前前缀”的 GDN 态。
///
/// `min_span` = 距 `fed` 小于本值的边界不单独切（防止 20-token 消息
/// 把 prefill 打碎）。`msg_snaps` 为空 = 逐字节旧行为。
// 结构性豁免：参数就是 prefill_step_chunk_msg 的调用面，拆结构体会在热路径多一层装箱。
#[allow(clippy::too_many_arguments)]
pub(crate) fn prefill_step_chunk_msg(
    fed: usize,
    prompt_len: usize,
    chunk_cfg: usize,
    tail_merge: usize,
    page: usize,
    msg_snaps: &[usize],
    hard_snaps: &[usize],
    min_span: usize,
) -> Option<usize> {
    let remaining = prompt_len.checked_sub(fed)?;
    if remaining == 0 {
        return None;
    }
    // L4:尾块合并(与尺寸无关的宿主税)
    let mut step = if remaining <= chunk_cfg.saturating_add(tail_merge) {
        remaining.max(1)
    } else {
        remaining.min(chunk_cfg).max(1)
    };
    // 页对齐(**只看尾端**:最后一段 + 尾端不对齐 + 有可落的整页边界)。
    //
    // **每个请求必须落一张页对齐快照**(2026-11-15 用户裁决；优先级高于
    // 2026-11-13 的“小尾巴省一个 chunk”优化)：末段一律切到最后一个
    // 整页边界，残余 <page 单独成块。`capture_gdn_snap` 只在
    // `fed % page == 0` 时推进链游标/拍快照 ⇒ 不切这一刀，小追加
    // （≤1024 tok）会让复用面永远停在旧边界、累计尾巴每轮白重算
    // （27B 实测：cached 卡 3488 六轮，重算 203→1068 tok，TTFT 157→496ms）。
    //
    // 对齐的代价 = 本轮多一个 <page 的固定税块（≈90~130ms）；对“一次请求
    // 只问一句”的纯 chat 是净亏，但对 agent 追问（每轮都会续写）是
    // 必须的锚点。配置侧无需旋钮（2026-11-16 键已删）：末段页对齐由
    // `prefill_align_page` 的 `prefix_cache` 门控，关缓存档不受影响。
    //
    // **有界小尾巴例外**（2026-11-26）：已有前缀的追加 ≤ 4 页时不再为
    // 页对齐多切一个 <page 的残块。agent 追问的典型增量只有几十 token；
    // `page=32` 会把 42 tok 切成 32+10 两块，每块 ~130ms 固定税，
    // 实测 client TTFT 338–446ms。跳过对齐后本轮少一块，下一轮从
    // 旧页边界复用，最多重算 4 页（128 tok）。增量超过 4 页时仍走
    // 2026-11-15 的“每请求落页对齐快照”，累计尾巴有界。
    // 硬快照点（可删图锚点）仍优先于本例外。
    let small_tail = fed > 0 && step == remaining && remaining <= MSG_SPLIT_MIN_REMAINING;
    let skip_tail_align = fed > 0
        && step == remaining
        && page > 0
        && remaining <= page.saturating_mul(SMALL_TAIL_ALIGN_SKIP_PAGES);
    if page > 0 && step == remaining && !skip_tail_align && !(fed + step).is_multiple_of(page) {
        let last_boundary = (fed + step) / page * page;
        if last_boundary > fed {
            step = last_boundary - fed;
        }
    }
    // **硬快照点**（2026-11-13）：可删图锚点必须命中，即使落在小尾块里 ——
    // 这是删除发生时“图前前缀”唯一的 GDN 恢复面。比消息边界优先。
    //
    // 尾块守护页（旧 `prompt_end - page`）不再单独强切：页对齐已经在
    // `prompt_end` 拍快照；有界小尾巴跳过对齐时本轮本来就不拍尾快照，
    // 留到累计 >4 页再对齐。否则 42 tok 的 append 会被强切成 32+10。
    let end = fed + step;
    if let Some(&b) = hard_snaps.iter().find(|&&b| b > fed && b < end) {
        return Some(b - fed);
    }
    // 消息边界：只在**正常步长内部**提前切，不扩大 step。
    // 取第一个 `>= fed + min_span` 且 `< fed + step` 的点；`== end`
    // 不需要切（该块本来就在边界结束，snap_keep 会认它）。
    // 小尾块不切：agent append 的 82 tok 尾巴里常含 2~3 个消息边界，
    // 逐边界切会把一个 104ms 的块打碎成 3~4 个固定税块。
    if !msg_snaps.is_empty() && !small_tail {
        let lower = fed.saturating_add(min_span);
        let end = fed + step;
        // `b > fed` 是硬条件：上一块恰好在消息边界结束时，本块 fed 就等于
        // 该点；再切一次会得到 step=0（零元素 prefill ⇒ 算子准入失败）。
        if let Some(&b) = msg_snaps
            .iter()
            .find(|&&b| b > fed && b >= lower && b < end)
        {
            step = b - fed;
        }
    }
    Some(step)
}

/// **本轮该拍的页边界**(纯函数;`engine::DECODE_SNAP_STRIDE`;§9.1(6)a)。
///
/// 语义 = 本轮提交 `(pos, fed_new]` 跨过的**最大**页边界 `b`,且该边界
/// 页号是 `stride` 的整数倍(spec 轮提交 ≤ depth+1 ≤ 8 行 < 页 32 ⇒
/// 一轮最多跨一个边界;`stride` 只是节流,不参与位置)。
/// `None` = 本轮不拍(未跨边界 / 跨的边界不在步长上 / 关或页宽为 0)。
///
/// **为何取最大**:链身份与快照只增不减 ⇒ 下一个 turn 的复用面只认
/// "离链头最近的那个在场边界";小的边界留给旧调用点(prefill 段已逐块
/// 拍,见 `capture_gdn_snap` 的链推进)。
pub(crate) fn decode_boundary_in(
    pos: usize,
    fed_new: usize,
    page: usize,
    stride: usize,
) -> Option<usize> {
    if page == 0 || stride == 0 {
        return None;
    }
    let b = fed_new / page * page; // 最大页边界 ≤ fed_new
    (b > pos && (b / page).is_multiple_of(stride)).then_some(b)
}

/// 排队 turn → 事实（准入面）
fn facts_of_queued(t: &crate::turn::Turn) -> crate::sched_policy::TurnFacts {
    crate::sched_policy::TurnFacts {
        turn: t.id,
        session: t.session_id,
        prompt_tokens: t.prompt_ids.len(),
        // 准入只扣设备已驻留命中；Host/Disk 命中回灌还要占槽（见 `resident_cached`）。
        cached_tokens: t.resident_cached,
        max_new: t.reserve_new,
        fed: 0,
        out_len: 0,
        phase: crate::sched_policy::PhaseSz::Prefill,
        spec: false,
    }
}

/// 活跃 turn → 事实（准入/相位共用）
fn facts_of_active(a: &crate::turn::ActiveTurn) -> crate::sched_policy::TurnFacts {
    let fed = a.fed.min(a.prompt_ids.len());
    crate::sched_policy::TurnFacts {
        turn: a.id,
        session: a.session_id,
        prompt_tokens: a.prompt_ids.len(),
        cached_tokens: a.cached_start.min(a.prompt_ids.len()),
        max_new: a.reserve_new,
        fed,
        out_len: a.out.len(),
        phase: if fed < a.prompt_ids.len() {
            crate::sched_policy::PhaseSz::Prefill
        } else {
            crate::sched_policy::PhaseSz::Gen
        },
        spec: false,
    }
}

/// **调度几何**（boot 静态；`sched_policy::Limits` 的注入面）
fn admission_limits<D: DeviceClient>(
    device: &crate::running::DeviceSet<D>,
    boot: &crate::running::BootCtx,
) -> crate::sched_policy::Limits {
    let page = device.dev.pool.geom.page.max(1);
    crate::sched_policy::Limits {
        page,
        max_batch: boot.cfg.knobs.max_batch.max(1),
        gdn_slots: boot.cfg.knobs.gdn_slots.max(1),
        oversub: boot.cfg.knobs.kvmem_virtualization,
        workspace_pages: boot.cfg.knobs.workspace_per_req.div_ceil(page),
        chunk_pages: boot.cfg.prefill_chunk.div_ceil(page),
        // 池保留 = **引擎自算**（按池比例、上限 8 页；小池不被"保留"
        // 吃光）。2026-11-16 认领：这个值是池几何的函数，操作员没有
        // 信息量去覆盖它（旧键 `[runtime] reserve_pages` 已删）。
        reserve_pages: (device.dev.pool.geom.nb / 64).min(8),
    }
}

#[allow(clippy::type_complexity)] // 返回的是 fresh 计划的四元组，别名会藏住语义
/// **起点真正需要先行腾出的空闲槽数**（`ensure_start_chain` 唯一算式）。
///
/// 会话块表里的 Host 占位符已经计入 `table_len`，但 begin 的 `store_load`
/// 会把它们逐个换成真实设备槽 ⇒ 必须同时计入 `pending_loads`。旧实现只算
/// `target_pages - table_len`，全是占位符时 delta=0 直接跳过腾位，回灌时撞
/// `回灌计划槽不足`。
fn start_slots_needed(target: usize, table_len: usize, pending_loads: usize, page: usize) -> usize {
    let page = page.max(1);
    target
        .div_ceil(page)
        .saturating_sub(table_len)
        .saturating_add(pending_loads)
}

type FreshPlan = (
    usize,
    Option<owl_store::SnapKey>,
    Vec<(usize, owl_store::ChainHash)>,
    Option<LazySeed>,
);

fn plan_fresh(memory: &mut crate::running::Memory, turn: &crate::turn::Turn) -> Result<FreshPlan> {
    memory.bank.reset_session_for_rebuild(turn.session_id)?;
    Ok((0, None, Vec::new(), None))
}

/// **准入留队 + 超时终局**（Queue / EvictThen 共用；唯一计时口）。
///
/// 没有这条，`EvictThen` 会在“store 搬完仍是 EvictThen”时绕过
/// `admission_max_wait_ms`，每拍重试但永不出队。计时从第一次留队起算，
/// 超时响亮拒（`queue_timeout`），由服务面翻 429。
fn queue_admission(
    ingress: &mut crate::running::Ingress,
    boot: &crate::running::BootCtx,
    turn: u64,
    reason: String,
) -> PlannedAdmission {
    let started = match ingress.admit_wait() {
        Some((id, t0)) if id == turn => t0,
        _ => {
            ingress.set_admit_wait(turn);
            owl_shared::log_info!("store", "准入：turn {turn} 排队等待 — {reason}");
            std::time::Instant::now()
        }
    };
    let waited = started.elapsed().as_millis() as u64;
    if waited >= boot.cfg.knobs.admission_max_wait_ms() {
        return PlannedAdmission::Reject {
            code: "queue_timeout",
            reason: format!("准入拒绝：排队 {waited}ms 仍无法腾位（{reason}）"),
        };
    }
    PlannedAdmission::Queue(reason)
}

impl<D: DeviceClient> Engine<D> {
    /// **设备快照换键（两 rank 池 + store 账一次成功或回滚）**。
    ///
    /// 顺序律：先确认设备/peer 槽上真有旧键（纯查询），再改 store 账；
    /// 若随后池侧重键意外失败，回滚 store 与已改的 rank，绝不留“账已换、
    /// 槽仍旧”的半态。返回 `false` = store 侧合法拒绝（new 已在账/旧键共享），
    /// 与设备槽不平的结构错误区分开。
    fn rekey_snap_on_device(
        &mut self,
        old: owl_store::SnapKey,
        new: owl_store::SnapKey,
    ) -> Result<bool> {
        if self.device.dev.pool.snap_slot_of(old).is_none() {
            return Err(ModelError::EngineInvariant {
                what: format!(
                    "snap rekey: 设备池槽上没有旧键 {old:?} → {new:?}（账/槽不平）"
                ),
            });
        }
        if let Some(p) = self.device.peer.as_ref() {
            if p.pool.snap_slot_of(old).is_none() {
                return Err(ModelError::EngineInvariant {
                    what: format!(
                        "snap rekey: peer 设备池槽上没有旧键 {old:?} → {new:?}（账/槽不平）"
                    ),
                });
            }
        }
        if !self.memory.rekey_snap(old, new) {
            return Ok(false);
        }
        if !self.device.dev.pool.snap_rekey(old, new) {
            if !self.memory.rekey_snap(new, old) {
                owl_shared::log_error!(
                    "store-rollback",
                    "snap rekey 设备槽回滚再失败(old={old:?},new={new:?})"
                );
            }
            return Err(ModelError::EngineInvariant {
                what: format!(
                    "snap rekey: 设备池槽重键失败 {old:?} → {new:?}（预检通过后仍失败，账/槽不平）"
                ),
            });
        }
        if let Some(p) = self.device.peer.as_mut() {
            if !p.pool.snap_rekey(old, new) {
                let _ = self.device.dev.pool.snap_rekey(new, old);
                if !self.memory.rekey_snap(new, old) {
                    owl_shared::log_error!(
                        "store-rollback",
                        "snap rekey peer 失败后 store 回滚再失败(old={old:?},new={new:?})"
                    );
                }
                return Err(ModelError::EngineInvariant {
                    what: format!(
                        "snap rekey: peer 设备池槽重键失败 {old:?} → {new:?}（预检通过后仍失败，账/槽不平）"
                    ),
                });
            }
        }
        Ok(true)
    }

    /// 快照是否**真的有内容载体**（账 != 内容）。
    ///
    /// 三层对账用：`StateStore::locate` 说 Gpu/Host/Disk 只代表层账，
    /// 槽/宿主缓冲/盘文件可能已是幽灵（旧盘池/失败回滚残留）。图像删除的
    /// 布局重挂不能把幽灵当恢复点，否则 restore 会丢键/空恢复。
    fn snap_physically_present(&self, key: owl_store::SnapKey) -> bool {
        match self.memory.state_locate(key) {
            Some(owl_store::Tier::Gpu) => self.device.dev.pool.snap_slot_of(key).is_some(),
            Some(owl_store::Tier::Host) => self.memory.bank.snap_host_contains(key),
            Some(owl_store::Tier::Disk) => self.memory.bank.snap_disk_contains(key),
            None => false,
        }
    }

    /// **合批行派生**(B5.1;host 侧,零 await):刷新块链(可能跨页增长)并
    /// 算出本步物理槽。与单行 `Decode` 分支的派生逐式同源(pos+1 行)。
    fn decode_row_of(&mut self, idx: usize) -> Result<RowSpec> {
        let (turn, sid, gdn_slot, pos, token, grant) = {
            let a = &self.ingress.active_slice()[idx];
            let token = *a.out.last().ok_or_else(|| ModelError::EngineInvariant {
                what: "合批 decode:行 out 为空(相位判定漂移)".into(),
            })?;
            (a.id, a.session_id, a.gdn_slot, a.fed, token, a.grant)
        };
        let grew = {
            let before = self.memory.session(sid)?.block_table.len();
            // H2 已由 pump 的 Acquire(Grow) 预留；这里只纯分配
            // (`generation_target` 覆盖 verify+propose)。
            self.memory.ensure_for_len(sid, grant, pos + 1)? != before
        };
        let page = self.device.page();
        let kv_slot = {
            let s = self.memory.session(sid)?;
            let b = s.block_table[pos / page];
            b * page as u32 + (pos % page) as u32
        };
        Ok(RowSpec {
            turn,
            session_id: sid,
            token,
            pos,
            kv_slot,
            kv_len: pos + 1,
            gdn_slot,
            grew,
        })
    }

    /// **合批 spec 行派生**：刷新块链到本 verify 块尾，返回 grew。
    fn spec_row_of(&mut self, idx: usize, depth: usize) -> Result<SpecRow> {
        let (turn, sid, gdn_slot, pos, token, grant) = {
            let a = &self.ingress.active_slice()[idx];
            let token = *a.out.last().ok_or_else(|| ModelError::EngineInvariant {
                what: "合批 spec:行 out 为空(相位判定漂移)".into(),
            })?;
            (a.id, a.session_id, a.gdn_slot, a.fed, token, a.grant)
        };
        let need = pos + depth + 1;
        let grew = {
            let before = self.memory.session(sid)?.block_table.len();
            self.memory.ensure_for_len(sid, grant, need)? != before
        };
        Ok(SpecRow {
            turn,
            token,
            pos,
            gdn_slot,
            grew,
            depth,
        })
    }

    /// 准入容量快照（诊断：`/debug/vram → batch.capacity`）
    pub fn capacity_probe(&self) -> Result<(owl_store::StoreFacts, crate::sched_policy::Capacity)> {
        let l = admission_limits(&self.device, &self.boot);
        let s = self.memory.bank.store_facts()?;
        // 用一个"零成本"的代表 turn 报容量：取当前账上最大在跑尺寸，
        // 没有在跑时用 1 页（n_mem 于是等于"还能进几个 1 页的人"，仅供观察）。
        let facts = self.ingress.actives().map(facts_of_active).next();
        let rep = facts.unwrap_or(crate::sched_policy::TurnFacts {
            turn: 0,
            session: 0,
            prompt_tokens: 0,
            cached_tokens: 0,
            max_new: 0,
            fed: 0,
            out_len: 0,
            phase: crate::sched_policy::PhaseSz::Gen,
            spec: false,
        });
        let cap = self.ingress.admission_capacity(&l, &s, &rep);
        Ok((s, cap))
    }

    /// **排队 turn 的命中重算**（2026-11-25）。
    ///
    /// `submit` 在 `session_busy` 时把 `cached_hit` 冻结为 0（见
    /// `running.rs::submit_session_checked`），这个 0 会一直被 `facts_of_queued`
    /// 用于准入预算。对“第一个请求还在 decode、第二个同前缀请求已进入队列”
    /// 的场景，准入会按全量 prompt 预留，池不够时直接 no_memory；即使后来
    /// 首请求结束，也不会重算。
    ///
    /// 现在 prefill 页边界已把在飞前缀登记进共享树（`capture_gdn_snap_tail`），
    /// 准入前可以按内容身份重算一次命中面。只更新**预算估值**；真正的
    /// `cached_start` 仍由 `plan_prefix_reuse` 在起跑时落账。
    fn refresh_queued_cached_hit(&mut self, ci: usize) -> Result<()> {
        let page = self.device.page1();
        let facts = {
            let t = self
                .ingress
                .queued(ci)
                .ok_or_else(|| ModelError::EngineInvariant {
                    what: format!("刷新命中:队列下标 {ci} 越界"),
                })?;
            owl_store::RequestPrefixFacts {
                page,
                prefix_cache: self.boot.cfg.knobs.prefix_cache,
                session: Some(t.session_id),
                prompt_ids: &t.prompt_ids,
                img_spans: &t.img_spans,
                positions: &t.positions,
                positions_gap: t.positions_gap,
                deletion: t
                    .deletion
                    .as_ref()
                    .map(|plan| owl_store::RequestDeletionFact {
                        first_a: plan.first().map(|f| f.a),
                        total_tokens: plan.ranges.iter().map(|r| r.b.saturating_sub(r.a)).sum(),
                    }),
                deletion_ranges: t
                    .deletion
                    .as_ref()
                    .map(|plan| plan.ranges.as_slice())
                    .unwrap_or(&[]),
                session_busy: false,
            }
        };
        // 命中估值唯一产地 = store（删图轮返回 None = 不在此刷新）。
        let Some(plan) = self.memory.bank.plan_queued_prefix(&facts)? else {
            return Ok(());
        };
        if let Some(t) = self.ingress.queued_mut(ci) {
            if plan.cached > t.cached {
                t.cached = plan.cached;
            }
            // 驻留量随 eviction 可降；每拍按当前设备实况重写，只升不降会低报预留。
            t.resident_cached = plan.resident_cached;
        }
        Ok(())
    }

    /// **启动一个排队 turn**（纯 host 账：准入登记/前缀匹配/块链/GDN 行/装配）。
    ///
    /// 从 `schedule()` 抽出（2026-10-20）：准入判决必须**在启动之外**做
    /// `Hold/Reject` —— 判决嵌在启动体里时，Hold 早退会停摆已有活跃、
    /// 不早退则队首照常被弹起（准入形同虚设）。**行为逐字节不变**。
    /// **测试专用旧路径**（历史 Grant 三步落账）。生产走 `start_one_planned`。
    #[cfg(test)]
    pub(crate) async fn start_one(
        &mut self,
        turn: crate::turn::Turn,
        grant: owl_store::Grant,
    ) -> Result<BeginPlan> {
        let grant_id = grant.id;
        // **准入登记**(S3b §23.2):turn 从此占用一块保留额(实占随
        // `sync_pool_account` 在段边界更新;天花板门 count 靠它)。
        self.memory.bank.register_active_turn(turn.id, 0, 0)?;
        self.ingress.clear_admit_wait();
        // **S2b(§28):turn 起借 GDN 行**(账在 store:行 = 活跃 turn 的资源;
        // 物理行号就是账里的行号 —— 一本账,不两份)。行耗尽 = 响亮拒
        // (`Exhausted`;正常路径由准入面 `gdn_slots` 天花板先挡)。
        let gdn_row = match self.memory.bank.borrow_gdn_row(turn.id) {
            Ok(row) => row,
            Err(e) => {
                // 行耗尽是"拒绝启动"而非"引擎故障"——准入账已登记，必须收口。
                // 此刻**没有拿到行**（borrow 失败），传 None。
                self.rollback_failed_start(turn.id, None, turn.session_id);
                return Err(e.into());
            }
        };
        // **P0-4 x P1-5**：行也进同一本 ReservationLedger（turn 生命周期）。
        // 失败回滚：行已借出 ⇒ 必须显式还，否则 `row_owners` 残留、反复失败
        // 会耗尽行池（F-17）。
        let row_grant = match self.memory.bank.reserve_row(turn.id) {
            Ok(g) => g,
            Err(e) => {
                self.rollback_failed_start(turn.id, Some(gdn_row), turn.session_id);
                return Err(e.into());
            }
        };
        debug_assert_eq!(row_grant.kind, owl_store::ReservationKind::Row);
        self.start_one_committed(turn, grant_id, gdn_row).await
    }

    /// **已提交准入后的启动**（plan/commit 路径）：
    /// `commit_admission` 已把 Grant + admission + GDN 行一次落账；这里只做
    /// 前缀计划/块链/GDN 行使用，不再重复改准入账。
    pub(crate) async fn start_one_planned(
        &mut self,
        turn: crate::turn::Turn,
        applied: owl_store::AdmissionApplied,
    ) -> Result<BeginPlan> {
        self.ingress.clear_admit_wait();
        self.start_one_committed(turn, applied.grant.id, applied.gdn_row)
            .await
    }

    async fn start_one_committed(
        &mut self,
        turn: crate::turn::Turn,
        grant_id: owl_store::ReservationId,
        gdn_row: usize,
    ) -> Result<BeginPlan> {
        // E2c 复用形态:**PrefixHit(内容寻址,块链复用 + 快照恢复)/ Fresh(全量)**
        //
        // **S2(§25.1①)删掉 GuardHit 快路**:idle 会话不再持设备表 ⇒
        // "同会话原样复用块链"这条快路不再成立(表已释放),"同会话增量"
        // 由**内容寻址**接管:tokens 前缀一致 ⇒ 命中;客户端改写历史 ⇒
        // 命中自然变短(自回退全量)—— 守卫(isolation)的活由内容身份干,
        // 少一条与内容寻址并行的"账本信任"路径。
        // **前缀无感删除**(2026-10-23):先试"历史里正好少了一段**已标记**
        // 图像"。命中 ⇒ 后缀页保留 + 位置洞 + 零重算;不命中 ⇒ 逐字节旧路径
        // (G5 兜底,`plan_image_delete` 全程纯读,失败零副作用)。
        // **前缀无感删除 = leave-gap 唯一路径**(2026-10-26):删图后保留
        // 幸存 position、不转 K;不命中则逐字节旧前缀复用路径。
        // **起点分配目标**（唯一算式；分配在 plan 之后按真实表长算缺口 ——
        // 见 `ensure_start_chain`）。
        //
        // 锁①后半(2026-10-19):非虚拟化档覆盖整条 prompt;虚拟化档只长到
        // 首个 chunk 的那几页,后续由 `execute_prefill` 逐 chunk 增量长。
        let start_target = if self.boot.cfg.knobs.kvmem_virtualization {
            prefill_step_chunk_msg(
                0,
                turn.prompt_ids.len(),
                self.boot.cfg.prefill_chunk,
                prefill_tail_merge_for(self.boot.cfg.prefill_chunk),
                prefill_align_page(self.boot.cfg.knobs.prefix_cache, self.device.page()),
                &turn.msg_snaps,
                &turn.evict_snaps,
                crate::engine::SNAP_MSG_MIN_SPAN,
            )
            .unwrap_or(1)
        } else {
            turn.prompt_ids.len()
        };
        // **位置压实判定**（图片 leave-gap 的位置空洞用尽；2026-11-08）。
        //
        // 只看位置高水位：`pos_hi + max_new >= pos_cap` ⇒ 本 turn 不再走
        // leave-gap（这次不秒回），而是**重置位置账 + 冷灌**。`pos_cap =
        // max_context_length + gap 预留`；正常（非 gap）会话 pos_hi = n_tokens ≤ max_context_length，
        // 永远不会触发。
        let consolidate = {
            let pos_hi = turn
                .positions
                .iter()
                .flat_map(|p| p.iter())
                .copied()
                .max()
                .unwrap_or(-1);
            let pos_cap = self
                .boot
                .cfg
                .max_context_length_tokens
                .saturating_add(self.boot.cfg.knobs.gap_reserve);
            turn.positions_gap
                && crate::running::needs_consolidation(pos_hi, turn.spec.max_new, pos_cap)
        };
        let mut turn = turn;
        if consolidate {
            let pos_before = turn
                .positions
                .iter()
                .flat_map(|p| p.iter())
                .copied()
                .max()
                .unwrap_or(-1);
            // 重置会话位置账 ⇒ 之后 `prompt_positions` 走 compact 分支
            self.memory
                .bank
                .reset_session_for_rebuild(turn.session_id)?;
            let (pos, gap) = self.prompt_positions(
                Some(turn.session_id),
                &turn.prompt_ids,
                &turn.img_spans,
                None,
            )?;
            turn.positions = pos;
            turn.positions_gap = gap;
            owl_shared::log_info!(
                "img-evict",
                "位置压实：turn {} session={:#x} pos {pos_before} → {}（tokens {}，pos_cap {}）⇒ 本次冷灌并复用紧凑前缀",
                turn.id,
                turn.session_id,
                turn.positions.iter().flat_map(|p| p.iter()).copied().max().unwrap_or(-1),
                turn.prompt_ids.len(),
                self.boot.cfg.max_context_length_tokens.saturating_add(self.boot.cfg.knobs.gap_reserve)
            );
            owl_shared::metrics::with_metrics_store(|m| {
                m.counter_add("img_evict.consolidate", 1, file!(), line!());
            });
        }

        // **硬护栏**：本 turn 用到的位置必须落在 rope 表内（核里对 pos 无边界
        // 检查 —— `rope_f32.cu` 直接 `cos_t[p*half]`）。表长 = max(模型原生,
        // max_context_length + gap 预留)；压实后 pos_hi 是紧凑坐标，正常远低于表长。
        {
            let table = self.device.dev.boot.rope.max_pos();
            let pos_hi = turn
                .positions
                .iter()
                .flat_map(|p| p.iter())
                .copied()
                .max()
                .unwrap_or(-1)
                .max(0) as usize;
            if pos_hi.saturating_add(turn.spec.max_new) >= table {
                return Err(ModelError::Msg(format!(
                    "rope 位置越界：pos_hi {pos_hi} + max_new {} ≥ 表长 {table}                     （gap 预留未接线 / 位置压实未触发）",
                    turn.spec.max_new
                )));
            }
        }

        let t_prep = std::time::Instant::now();
        #[allow(clippy::type_complexity)] // 内联准备段的四元组，别名会藏住语义
        let prep = (|| -> Result<(
            usize,
            Option<owl_store::SnapKey>,
            Vec<(usize, owl_store::ChainHash)>,
            Option<ImageExec>,
            Option<LazySeed>,
        )> {
            let (cached_len, restore_key, pending_loads, image_exec, lazy_view) =
                if consolidate {
                    // 压实：位置账已归零，直接复用缓存里的紧凑前缀（不走 leave-gap）
                    let (c, r, pl, lz) = self.plan_prefix_reuse(&turn)?;
                    (c, r, pl, None, lz)
                } else if turn.deletion.is_some() {
                    match self.plan_image_leave_gap(&turn)? {
                        Some(p) => {
                            let (c, r, pl, im) = self.apply_image_leave_gap(p, &mut turn)?;
                            (c, r, pl, im, None)
                        }
                        None => {
                            let (c, r, pl, lz) = self.plan_prefix_reuse(&turn)?;
                            (c, r, pl, None, lz)
                        }
                    }
                } else {
                    let (c, r, pl, lz) = self.plan_prefix_reuse(&turn)?;
                    (c, r, pl, None, lz)
                };
            Ok((cached_len, restore_key, pending_loads, image_exec, lazy_view))
        })();
        let (cached_len, restore_key, pending_loads, mut image_exec, lazy_view) = match prep {
            Ok(v) => v,
            Err(e) => {
                self.rollback_failed_start(turn.id, Some(gdn_row), turn.session_id);
                return Err(e);
            }
        };
        // **Disk 快照重挂必须在布局/持有者落账与恢复之前完成**（三层衔接）：
        // 之前拖到 `execute_begin` 才 rename/rekey，导致 active turn 在 pin
        // 新恢复键时新键还不在状态账；同时磁盘幽灵重挂若失败也只能晚发声。
        if let Some(ex) = image_exec.as_mut() {
            if !ex.snap_disk.is_empty() {
                if let Err(e) = self.memory.execute_snap_disk_ops(&ex.snap_disk).await {
                    self.rollback_failed_start(turn.id, Some(gdn_row), turn.session_id);
                    return Err(e);
                }
                ex.snap_disk.clear();
            }
        }
        // A7 测试专用：模拟“plan 已给出 restore key，begin 前被别处删掉”。
        #[cfg(test)]
        if self.fault_drop_restore_after_plan {
            self.fault_drop_restore_after_plan = false;
            if let Some(key) = restore_key {
                if let Err(e) = self
                    .memory
                    .drop_snap_asset_for_admit(&mut self.device, key, false)
                {
                    owl_shared::log_warn!("test", "故障注入:删 restore key 失败: {e}");
                }
            }
        }
        // **缓存资产缺失 = 重算，不是拒绝服务**（2026-12-01 用户裁决）：
        // 唯一允许拒服务的是资源不足。恢复点/待回灌块在 plan 之后被逐出时，
        // 旧路径会在 begin 撞 `身份未登记:快照` / `回灌前置:块不在宿主层`
        // 并把整个 turn 弃置。这里在启动前做一次资产自检；缺失就退回
        // fresh（prompt 不变，从头冷灌），保证请求成功。
        let cache_asset_missing = restore_key
            .is_some_and(|k| self.memory.state_locate(k).is_none())
            || (!self.memory.bank.state_free() && cached_len > 0 && restore_key.is_none())
            || pending_loads.iter().any(|(_, h)| {
                !self.memory.bank.kv_host_contains(*h) && !self.memory.bank.kv_disk_contains(*h)
            });
        let (cached_len, restore_key, pending_loads, image_exec, lazy_view) = if cache_asset_missing
        {
            owl_shared::log_warn!(
                "sched",
                "turn {} 缓存资产缺失(恢复点/待回灌块已过期)⇒ 退回 fresh 重算，不拒绝",
                turn.id
            );
            let (c, r, p, lz) = plan_fresh(&mut self.memory, &turn)?;
            (c, r, p, None, lz)
        } else {
            (
                cached_len,
                restore_key,
                pending_loads,
                image_exec,
                lazy_view,
            )
        };
        // **全量重建后的位置压实**（2026-11-13）：`cached_len == 0` 表示旧 K
        // 一点没复用，旧位置洞已没有存在理由。若仍拿旧 gapped positions
        // 冷灌，commit 会继续把会话标成 `positioned`，链不发布共享树；
        // 下一轮既没有树、又可能已释放表 ⇒ 0 命中。这里在 plan_fresh 已
        // rebase 之后重算紧凑位置（纯 host，无设备副作用）。
        if cached_len == 0 && turn.positions_gap {
            let (pos, gap) = self.prompt_positions(
                Some(turn.session_id),
                &turn.prompt_ids,
                &turn.img_spans,
                None,
            )?;
            turn.positions = pos;
            turn.positions_gap = gap;
            owl_shared::log_info!(
                "img-evict",
                "全量重建:session={:#x} turn={} 位置账压实为紧凑坐标（旧位置洞已无复用对象）",
                turn.session_id,
                turn.id
            );
            owl_shared::metrics::with_metrics_store(|m| {
                m.counter_add("img_evict.compact_fresh", 1, file!(), line!());
            });
        }
        let d_prep = t_prep.elapsed();
        // **起点分配**：按 plan 后的真实表长算缺口；池不够先让 store 把
        // 缓存 KV 下沉宿主（`step_need` 的 dev/have 估算可能偏小）。
        let t_ensure = std::time::Instant::now();
        if let Err(e) = self
            .ensure_start_chain(
                turn.id,
                turn.session_id,
                grant_id,
                start_target,
                restore_key,
                &pending_loads,
            )
            .await
        {
            self.rollback_failed_start(turn.id, Some(gdn_row), turn.session_id);
            return Err(e);
        }
        let d_ensure = t_ensure.elapsed();
        owl_shared::log_info!(
            "ttft",
            "turn {} setup: prep={:?} ensure={:?}（cached={} prompt={} target={}）",
            turn.id,
            d_prep,
            d_ensure,
            cached_len,
            turn.prompt_ids.len(),
            start_target
        );
        let begin = BeginPlan {
            session_id: turn.session_id,
            gdn_slot: gdn_row,
            restore_key,
            reset_gdn: cached_len == 0 && image_exec.is_none(),
            pending_loads,
            image_exec,
            lazy_view,
        };
        let ignore_eos = turn.spec.ignore_eos;
        let opts = turn.opts.clone();
        // 采样面合并(AGT-06):请求覆写按字段并入引擎 knobs;
        // 请求未表达采样意图 ⇒ 完全走 knobs(flavor 语义不变)
        let (eff_sampler, sampler_on) = match opts.sampler {
            Some(o) if !o.is_empty() => {
                let mut s = self.boot.cfg.knobs.sampler;
                if let Some(t) = o.temp {
                    s.temp = t;
                }
                if let Some(k) = o.topk {
                    s.topk = k;
                }
                if let Some(p) = o.topp {
                    s.topp = p;
                }
                let on = s.temp > 0.0;
                (s, on)
            }
            _ => (
                self.boot.cfg.knobs.sampler,
                self.boot.cfg.knobs.sampler_enabled,
            ),
        };
        // **[N1 TurnBegin]**:turn 上设备 —— 归属 `Turn(id)`;类别 `Temp`
        //    (turn 域的一切分配都是临时面:激活/工作区/回退;常驻面在 boot 已归 System)
        let admit_id = turn.id;
        self.device.set_dev_ctx(
            owl_iface::handle::Owner::Turn(admit_id),
            owl_iface::handle::AssetClass::Temp,
        );
        // 排队时长（提交 → 起跑）：直方图 + 起跑时刻（墙钟 EWMA 用）
        let started_ms = crate::running::now_ms();
        self.ingress
            .turns
            .note_wait(started_ms.saturating_sub(turn.submitted_ms));
        let next_rope_pos = turn
            .positions
            .iter()
            .flat_map(|p| p.iter())
            .copied()
            .max()
            .unwrap_or(-1)
            .saturating_add(1);
        // **首 token 门**：起跑时按「新增 token」定预算并留一条可归因日志
        // （2026-11-16 用户裁决；见 `crate::ttft_gate`）。
        let ttft_prompt_tokens = turn.prompt_ids.len();
        let ttft_new_tokens = crate::ttft_gate::new_tokens(ttft_prompt_tokens, cached_len);
        let ttft_budget_ms = crate::ttft_gate::budget_ms(ttft_prompt_tokens, cached_len);
        owl_shared::log_info!(
            "ttft",
            "turn {} 起跑: prompt={} cached={} new={} gdn_row={} ⇒ 首 token 预算 {}ms",
            turn.id,
            ttft_prompt_tokens,
            cached_len,
            ttft_new_tokens,
            gdn_row,
            ttft_budget_ms
        );
        // **GDN 行唯一性硬门**：草稿 ring / spec 快照 / 目标 GDN 都按此号分区。
        // 两个活跃 turn 拿同一行 = 静默互相覆盖（并发实测候选：同 prompt 两路
        // greedy 输出首 token 后即分叉）。store 的借还账若漂移，这里响亮拒。
        if let Some(other) = self
            .ingress
            .turns
            .active
            .iter()
            .find(|a| a.gdn_slot == gdn_row)
        {
            return Err(ModelError::EngineInvariant {
                what: format!(
                    "GDN 行 {} 重复借出：turn {} 与在跑 turn {} 冲突",
                    gdn_row, turn.id, other.id
                ),
            });
        }
        // **DFlash2 文本影子账**（2026-11-29）：图片/pad/vision 边界不进入
        // 草稿序列；纯文本档与旧路径逐字节相同（prefix[i] == i）。
        let draft_text = {
            let mut special = Vec::new();
            if let Some(vlm) = self.device.dev.boot.vlm.as_ref() {
                let cfg = vlm.cfg();
                special.push(cfg.image_token);
                if let Some(t) = cfg.video_token {
                    special.push(t);
                }
            }
            for s in ["<|vision_start|>", "<|vision_end|>"] {
                if let Ok(v) = self.boot.tok.try_encode(s) {
                    if v.len() == 1 {
                        special.push(v[0]);
                    }
                }
            }
            crate::exec::draft_text::plan(
                &turn.prompt_ids,
                &turn.img_spans,
                &turn.img_pads,
                &special,
            )?
        };
        // A3：restore key 是本 turn 的硬依赖，push 前先 pin；
        // capture 更新 last_snap 时走 replace_turn_snap。
        if let Some(key) = restore_key {
            self.memory.pin_snap_for_turn(turn.id, key)?;
        }
        self.ingress.push_active(crate::turn::ActiveTurn {
            id: turn.id,
            session_id: turn.session_id,
            gdn_slot: gdn_row,
            grant: grant_id,
            // 回滚键 = 当前 turn 的第一个已知边界;capture 后会被更新。
            last_snap: restore_key,
            last_snap_at: restore_key.map(|_| cached_len),
            reuse_snap: restore_key,
            reuse_snap_at: restore_key.map(|_| cached_len).unwrap_or(0),
            started_ms,
            prompt_ids: turn.prompt_ids,
            draft_text_ids: draft_text.ids,
            draft_text_prefix: draft_text.prefix,
            msg_snaps: turn.msg_snaps,
            msg_snap_roles: turn.msg_snap_roles,
            msg_snap_keys: turn.msg_snap_keys,
            evict_snaps: turn.evict_snaps,
            max_new: turn.spec.max_new,
            reserve_new: turn.reserve_new,
            positions: turn.positions,
            next_rope_pos,
            rope_gap: turn.positions_gap,
            ignore_eos,
            sampler: eff_sampler,
            sampler_on,
            stop: opts.stop,
            emitted: 0,
            trim_text_to: None,
            seed: opts.seed,
            first_token_ms: None,
            ttft_budget_ms,
            ttft_warned: false,
            out: Vec::new(),
            fed: cached_len,
            cached_start: cached_len,
            decoded: String::new(),
            // 视觉输入（主分支 V1–V5）：图像随 turn 携带，prefill 首块注入
            images: opts.images.clone(),
            // 视频输入（2026-12-15）：帧对已被服务面配好，随 turn 携带
            videos: opts.videos.clone(),
            img_spans: turn.img_spans,
            img_pads: turn.img_pads,
            vlm: None,
            vlm_peer: None,
            spec: crate::turn::TurnSpecState::default(),
        });
        Ok(begin)
    }

    /// **起点块表分配**（真实缺口 → 先腾位 → 再纯分配）。
    ///
    /// 不能只靠 `step_need` 的估算：它用 `dev/have` 近似复用面（快照边界
    /// 回退、池帽裁剪、宿主待回灌面都不在算式里），偏小时 `ensure_for_len`
    /// 直接撞 `Exhausted`（2026-11-06 真机：free 53 / delta 107，而缓存
    /// 8147 页明明可以下沉宿主）。这里按 plan 后的**真实表长**算缺口，
    /// 缺口大于空闲就先跑一次腾位（KV 下沉宿主 / 可驱逐面），再纯分配。
    async fn ensure_start_chain(
        &mut self,
        turn: u64,
        session_id: u64,
        grant: owl_store::ReservationId,
        target: usize,
        restore_key: Option<owl_store::SnapKey>,
        pending_loads: &[(usize, owl_store::ChainHash)],
    ) -> Result<()> {
        let page = self.device.page1();
        let (delta, table_len, hashes_len) = {
            let s = self.memory.session(session_id)?;
            let table = s.block_table.len();
            let hashes = s.block_hashes.len();
            (target.div_ceil(page).saturating_sub(table), table, hashes)
        };
        let restore_need = pending_loads.len();
        let free_need = start_slots_needed(target, table_len, restore_need, page);
        owl_shared::log_debug!(
            "kv-move",
            "ensure-start turn={turn} session={session_id:#x} target={target} table={table_len} hashes={hashes_len} delta={delta} restore={restore_need} need={free_need} free={}",
            self.memory.bank.slots_free(),
        );
        if free_need == 0 {
            return Ok(());
        }
        let free = self.memory.kv_block_stats().slots_free;
        if free < free_need {
            let shortage = free_need - free;
            owl_shared::log_info!(
                "store",
                "turn {turn} 起点缺口 {shortage} 槽（需 {free_need}=新增长 {delta}+待回灌 {restore_need} / 空闲 {free}）⇒ 先腾位"
            );
            // ⚠️ `Need.slots` = **绝对需求**（`plan_capacity` 自己减 `slots_free`）；
            // 传差额会把腾位量算成 `delta - 2*free`（free 大时直接 no-op）。
            // **本轮恢复点必须在保护面**：起点腾位是为 KV 腾槽，若把待恢复的
            // GDN 快照当冷快照逐掉，begin 会撞 `身份未登记:快照`，整个 turn
            // 被弃置（2026-12-01 3080 turn34 现场）。快照资产是 turn 的启动
            // 依赖，不是可牺牲缓存。
            // 本 turn 的两类启动依赖都必须在保护面：
            // - `restore_key`：begin 要恢复的 GDN 快照；
            // - `pending_loads`：leave-gap 新链待回灌的宿主/盘块。
            // 起点腾位若把它们当冷缓存逐掉，begin 会撞 `身份未登记:快照`
            // 或 `回灌前置:块不在宿主层`，整个 turn 被弃置。
            let protect_snaps: Vec<owl_store::SnapKey> = restore_key.into_iter().collect();
            let pending_chains: Vec<owl_store::ChainHash> =
                pending_loads.iter().map(|(_, h)| *h).collect();
            let protect = self.ingress.busy_protect(
                &mut self.memory.bank,
                &pending_chains,
                &protect_snaps,
            )?;
            let applied = self
                .pool_housekeeping_scoped(
                    owl_store::Need::kv(free_need, owl_store::NeedWhy::Grow),
                    &protect_snaps,
                    false, // 启动中间态：Grant 已提交、块表尚未落位，不能做配对对账
                    Some(protect),
                )
                .await?;
            owl_shared::log_info!(
                "store",
                "turn {turn} 起点腾位：KV 下沉 {} / 驱逐 {} / 溢盘 {} / 跳忙 {}",
                applied.offloaded,
                applied.dropped,
                applied.spilled,
                applied.skipped_busy
            );
        }
        let free_after = self.memory.kv_block_stats().slots_free;
        if free_after < free_need {
            return Err(ModelError::Msg(format!(
                "turn {turn} 起点容量不足：需 {free_need} 空闲槽（新增长 {delta} + 待回灌 {restore_need}），                 腾位后仅 {free_after}（并发在飞占满；请缩小上下文或等候前序 turn）"
            )));
        }
        if let Err(first) = self.memory.ensure_for_len(session_id, grant, target) {
            // **分配前最后一拍再腾一次**（2026-12-03）：`Grow` 钩子用的是
            // step_need 的估算，可能在当时 free 尚够；真正 `ensure_for_len`
            // 落地时池已被同拍并发 turn 吃掉，或 table 口径变了。这里用
            // 本 turn 的真实待恢复面再问一次 store，成功后重试分配；仍失败
            // 才把原错误上抛。
            owl_shared::log_warn!(
                "store",
                "turn {turn} 起点分配失败(尝试二次腾位后重试): {first}"
            );
            let protect_snaps: Vec<owl_store::SnapKey> = restore_key.into_iter().collect();
            let pending_chains: Vec<owl_store::ChainHash> =
                pending_loads.iter().map(|(_, h)| *h).collect();
            let protect = self.ingress.busy_protect(
                &mut self.memory.bank,
                &pending_chains,
                &protect_snaps,
            )?;
            self.pool_housekeeping_scoped(
                owl_store::Need::kv(free_need, owl_store::NeedWhy::Grow),
                &protect_snaps,
                false,
                Some(protect),
            )
            .await?;
            match self.memory.ensure_for_len(session_id, grant, target) {
                Ok(_) => {}
                Err(second) => {
                    // **池够就必须服务**（2026-12-04 用户裁决）：
                    // 二次腾位仍失败只有两种可能 ——
                    //   ① 池总量装不下本请求（真超池）；
                    //   ② 池够，但可逐面被“本会话自己的旧链”锁住
                    //      （本轮 `cached == 0` 时它没有任何复用价值）。
                    // ① 响亮报容量；② 把旧链还给缓存面后强制逐一轮，再试。
                    let page = self.device.page1().max(1);
                    let need_blocks = target.div_ceil(page);
                    let total = self.memory.bank.slots_total();
                    if need_blocks > total {
                        return Err(ModelError::Msg(format!(
                            "容量不足：本请求需 {need_blocks} 块 > 池总量 {total} 块\
                             （ctx {} tok / 页 {page}）—— 缩小上下文或扩容",
                            target
                        )));
                    }
                    let cached = self.ingress.active_cached_len(turn).unwrap_or(0);
                    if cached == 0 {
                        // 本轮零复用：旧链是纯缓存，先还给缓存面（可被驱逐/下沉）。
                        owl_shared::log_warn!(
                            "store",
                            "turn {turn} 起点分配二次失败且本轮零复用 ⇒ 释放会话 {session_id:#x} \
                             旧链（{} 块）再强制腾位",
                            self.memory
                                .session(session_id)
                                .map(|s| s.block_hashes.len())
                                .unwrap_or(0)
                        );
                        self.memory.bank.reset_session_for_rebuild(session_id)?;
                    }
                    let (_n, freed) = self
                        .memory
                        .evict_cold_sessions(
                            &mut self.device,
                            &self.ingress,
                            need_blocks,
                            session_id,
                        )
                        .await;
                    self.memory.sync_pool_account(&self.ingress)?;
                    owl_shared::log_warn!(
                        "store",
                        "turn {turn} 起点分配二次失败 ⇒ 强制腾位后重试（释放 {freed} 槽；原错: {second}）"
                    );
                    self.memory.ensure_for_len(session_id, grant, target)?;
                }
            }
        }
        let free_before_begin = self.memory.kv_block_stats().slots_free;
        if free_before_begin < restore_need {
            return Err(ModelError::Msg(format!(
                "turn {turn} 起点回灌槽不足：待回灌 {restore_need} 槽，腾位/分配后仅剩 {free_before_begin}"
            )));
        }
        // **草稿链同拍预留**（2026-12-13 §41.7）。
        //
        // 为什么要在准入就预留：MTP 草稿链走**独立页池**（`CachePolicy::Off`，
        // 一条满 ctx 的量），它不参与 target 的 LRU/下沉 ⇒ 池子吃干发生在
        // **decode 中途**，客户端看到的是 `out 0`（pump 错误），请求已经跑了一半。
        // 这里按本 turn 的 target（prompt + 生成长）一次性预留；失败 = 走同一套
        // 强制腾位（关 idle 会话会**连带还掉它们的草稿链**，见
        // `AgentSession::ephemeral` / `release_turn_table`）后重试一次；
        // 仍失败 = **准入拒**（带清楚的数量账，而不是中途炸）。
        self.reserve_mtp_chain(turn, session_id, target).await?;
        Ok(())
    }

    /// **MTP 草稿链的准入预留**（`ensure_start_chain` 的尾部；纯 store 面，零设备）。
    ///
    /// 覆盖量 = 本 turn 的 target + `depth`（链步最多写 depth-1 行到未来位置）
    /// + 一页（tail 取整）。`ring` 档不领页（表由环形映射维护）⇒ 跳过。
    async fn reserve_mtp_chain(&mut self, turn: u64, session_id: u64, target: usize) -> Result<()> {
        let spec = &self.device.dev.spec_rt;
        if !spec.is_qwen4_mtp() || spec.mtp_ring().is_some() || spec.depth() == 0 {
            return Ok(());
        }
        let page = self.device.page1().max(1);
        let depth = spec.depth();
        let cover = target + depth + page;
        let need_pages = cover.div_ceil(page);
        // **池不够先放空闲会话的链**（2026-12-11）：草稿链是纯派生资产，
        // 放掉只是下次重建；而"别的会话的链"会让冷长 turn 连 req 都发不出去
        // （实测 32k→64k→235k 连跑：前两发的链占 3000+ 页 ⇒ 235k 需 7361 页被拒）。
        {
            let need = need_pages;
            let busy: std::collections::HashSet<u64> = self
                .ingress
                .turns
                .active
                .iter()
                .map(|a| a.session_id)
                .chain(self.ingress.queued_session_ids())
                .chain(std::iter::once(session_id))
                .collect();
            if let Err(e) = self.memory.bank.mtp_release_idle(need, &busy) {
                owl_shared::log_warn!("store", "草稿链腾位失败（继续）：{e}");
            }
        }
        if let Err(first) = self.memory.bank.ensure_mtp_for_len(session_id, cover) {
            // 一次强制腾位：关 idle 会话会还它们的草稿链（临时会话更是 turn 末即还）。
            let (_n, freed) = self
                .memory
                .evict_cold_sessions(&mut self.device, &self.ingress, need_pages, session_id)
                .await;
            self.memory.sync_pool_account(&self.ingress)?;
            owl_shared::log_warn!(
                "store",
                "turn {turn} 起点:草稿链预留失败 ⇒ 强制腾位后重试（释放 {freed} 槽；原错: {first}）"
            );
            self.memory
                .bank
                .ensure_mtp_for_len(session_id, cover)
                .map_err(|second| {
                    ModelError::Msg(format!(
                        "容量不足：草稿链需 {need_pages} 页（cover {cover} tok / 页 {page}）                         但池腾位后仍不足 —— {second}。\
                         缩小 max_context_length，或让客户端复用会话 id（临时会话每 turn 都新建草稿链）"
                    ))
                })?;
        }
        Ok(())
    }

    /// **启动失败的半态回滚**（F-17）。
    ///
    /// `start_one` 已借的一切（准入账 / Grant / GDN 行）都经 store 的
    /// **单一围栏** `close_admission → StoreCore::finish_turn` 一次归还 ——
    /// 不逐项手还，避免"漏还一项"的经典半态（2026-11-06 真机 3080）。
    /// `gdn_row = None` = 行还没借到（`borrow_row` 失败）；`Some` = 行已借出。
    ///
    /// 行由围栏按 owner 收回；这里只做**正向核对**（`row_owner` 仍在 ⇒
    /// 围栏没跑完，响亮 WARN）。不二次归还：重复归还必定 `Invariant`，
    /// 拿错误当控制流会把真故障一起吞掉。
    fn rollback_failed_start(&mut self, turn_id: u64, gdn_row: Option<usize>, session_id: u64) {
        // **计划阶段已把复用链挂进会话表**（`plan_prefix_reuse` 对 m 块 incref）：
        // start 失败必须原样还掉，否则这些块 refs>1 ⇒ `sync_pool_account` 把整条
        // 链算进"会话持有面"（不可动面）⇒ 之后腾位搬不动、准入被拒。
        // 2026-11-06 双并发门实测：连续两次启动失败后 2.9 GiB 设备 KV 变成
        // `session_held`，`plan_need` 只能凑出 11/116 槽 ⇒ 池墙假死。
        if let Err(e) = self.memory.bank.release_session_chains(session_id) {
            owl_shared::log_warn!(
                "sched",
                "start_one 回滚:归还复用链失败(turn {turn_id}, session {session_id:#x}): {e}"
            );
        }
        self.memory.close_admission(&mut self.ingress, turn_id);
        // 单一围栏已还行：这里只核对"确实不在账上"（不再二次归还 ——
        // 重复归还必然 `Invariant`，用错误当控制流会把真故障也一起吞掉）。
        if let Some(row) = gdn_row {
            if self.memory.bank.gdn_row_owner(row).is_some() {
                owl_shared::log_warn!(
                    "sched",
                    "start_one 回滚:GDN 行 {row} 仍在账上（turn {turn_id}）—— 围栏未收走"
                );
            }
        }
        if let Err(e) = self.memory.sync_pool_account(&self.ingress) {
            owl_shared::log_warn!("sched", "start_one 回滚后账同步失败(turn {turn_id}): {e}");
        }
    }

    /// **Fresh 起跑**(零复用):释放旧块表/旧 MTP 链 + 会话账归零。
    /// **leave-gap 删除计划**(纯 host):摘掉被删图像页,保留前缀/后缀页,
    /// **不转 K、不移动幸存 token 的 position**。快照只换边界身份(元数据),
    /// 内容仍是同一份 GDN 状态/K。
    /// **旧会话整链 hit**（image-gap 专用）：共享树命中只到第一张图之前，
    /// 但会话 `block_hashes` 仍是整条旧链；用 carrier 把后缀槽一并取回。
    fn full_session_chain_hit(
        &self,
        session: u64,
        old_blocks: usize,
    ) -> Result<Option<owl_store::ChainHit>> {
        let Some(s) = self.memory.session_opt(session) else {
            return Ok(None);
        };
        if s.block_hashes.len() < old_blocks {
            owl_shared::log_warn!(
                "img-evict",
                "full-chain 不足:session={:#x} old_blocks={} block_hashes={} ⇒ None",
                session,
                old_blocks,
                s.block_hashes.len()
            );
            return Ok(None);
        }
        let hashes = &s.block_hashes[..old_blocks];
        let Some(slots) = full_chain_slots(session, hashes, |h| self.memory.bank.carrier_of(h))?
        else {
            return Ok(None);
        };
        Ok(Some(owl_store::ChainHit {
            matched_blocks: old_blocks,
            slots,
            hashes: hashes.to_vec(),
        }))
    }

    fn plan_image_leave_gap(&mut self, turn: &crate::turn::Turn) -> Result<Option<ImageLeaveGap>> {
        owl_shared::log_info!(
            "img-evict",
            "leave-gap 计划入口:session={:#x} turn={} deletion={}",
            turn.session_id,
            turn.id,
            turn.deletion.is_some()
        );
        if !self.boot.cfg.knobs.image_evict || !self.device.paged() {
            owl_shared::log_warn!("img-evict", "leave-gap 门关 ⇒ 不吸收");
            return Ok(None);
        }
        let page = self.device.page();
        if page == 0 {
            return Ok(None);
        }
        let Some(plan) = turn.deletion.as_ref() else {
            owl_shared::log_warn!("img-evict", "leave-gap 无删除计划 ⇒ 不吸收");
            return Ok(None);
        };
        // 单段也走 PageMap 路径：单段旧路径的 `k_pad` 直接按 padded 坐标
        // 比较后缀，图像 pad_before/after 换位时会得到 k_pad=0（真实 GUI
        // agent 每轮删最老一张时必现）。PageMap 用“幸存页拼回序列”再对
        // prompt，pad 由页映射吸收。
        if !plan.ranges.is_empty() {
            return self.plan_image_leave_gap_multi(turn, plan);
        }
        let Some(del) = plan.first() else {
            return Ok(None);
        };
        if del.a >= del.b || del.a % page != 0 || (del.b - del.a) % page != 0 {
            owl_shared::log_warn!(
                "img-evict",
                "leave-gap 删除计划非法:session={:#x} turn={} a={} b={} page={} ⇒ 不吸收",
                turn.session_id,
                turn.id,
                del.a,
                del.b,
                page
            );
            return Ok(None);
        }
        let (old, old_pos, old_spans, local_hit) = {
            let s = self.memory.session(turn.session_id)?;
            let local = s.local_chain_hit(page, s.tokens.len());
            (
                s.tokens.clone(),
                s.positions.clone(),
                s.img_spans.clone(),
                local,
            )
        };
        if old_pos.len() != old.len() {
            owl_shared::log_info!(
                "img-evict",
                "leave-gap 跳过:session={:#x} 旧位置账 {} ≠ token {}（上一版无位置账）",
                turn.session_id,
                old_pos.len(),
                old.len()
            );
            return Ok(None);
        }
        if del.b > old.len()
            || del.a > turn.prompt_ids.len()
            || turn.positions.len() != turn.prompt_ids.len()
        {
            owl_shared::log_warn!(
                "img-evict",
                "leave-gap 删除越界:session={:#x} turn={} del=[{},{}), old={}, raw={}, pos={} ⇒ 不吸收",
                turn.session_id,
                turn.id,
                del.a,
                del.b,
                old.len(),
                turn.prompt_ids.len(),
                turn.positions.len()
            );
            return Ok(None);
        }
        if old[..del.a] != turn.prompt_ids[..del.a] {
            owl_shared::log_warn!(
                "img-evict",
                "leave-gap 删点之前不一致:session={:#x} turn={} a={} ⇒ 不吸收",
                turn.session_id,
                turn.id,
                del.a
            );
            return Ok(None);
        }
        // **旧链命中**：gapped 会话的 suffix 不在共享树里，必须先用会话自己的
        // `block_hashes + block_table`（`session_local_hit`）；否则 `matched` 只到
        // 删点前的树前缀 ⇒ `keep=0` ⇒ 整个 suffix 每轮重算。
        let (mut hit, _session_local) = match local_hit {
            Some(h) => (h, true),
            None => {
                // 指纹 = 会话旧账(删点之前那些图仍在链里)—— 必须与当年登记时
                // **同一批**指纹,否则删点前的前缀也匹配不上(图像块身份含内容)。
                let old_tags = match self.memory.session_opt(turn.session_id) {
                    Some(sess) => crate::img_evict::block_tags_pos(
                        sess.tokens.len(),
                        page,
                        &sess.img_spans,
                        &sess.positions,
                    ),
                    None => Vec::new(),
                };
                let (h, _recall) = self.memory.bank.lookup_prefix_tagged(&old, &old_tags)?;
                (h, false)
            }
        };
        if hit.matched_blocks < old.len() / page {
            if let Some(full) = self.full_session_chain_hit(turn.session_id, old.len() / page)? {
                hit = full;
            }
        }
        // 链归属不再作为复用门槛：块身份已含非紧凑 position 签名，
        // 同 token 不同位置基的链不会撞哈希。跨会话复用同一身份是安全的。
        let a_blocks = del.a / page;
        let b_blocks = del.b / page;
        if hit.matched_blocks < a_blocks {
            owl_shared::log_info!(
                "img-evict",
                "leave-gap 旧前缀链不足:session={:#x} turn={} matched={} need={} 页 ⇒ 不吸收",
                turn.session_id,
                turn.id,
                hit.matched_blocks,
                a_blocks
            );
            return Ok(None);
        }
        // 后缀 = 删点之后逐 token 相同、且页对齐的段。
        let k_pad = old[del.b..]
            .iter()
            .zip(&turn.prompt_ids[del.a..])
            .take_while(|(x, y)| x == y)
            .count();
        let mut keep = (k_pad / page).min(hit.matched_blocks.saturating_sub(b_blocks));
        if keep == 0 {
            owl_shared::log_info!(
                "img-evict",
                "leave-gap 后缀无可复用整页:session={:#x} turn={} k_pad={k_pad} page={page} matched={} a_blk={a_blocks} b_blk={b_blocks} first_slot={:?} ⇒ 不吸收",
                turn.session_id,
                turn.id,
                hit.matched_blocks,
                hit.slots.get(b_blocks).copied().flatten()
            );
            return Ok(None);
        }
        // 至少一个后缀边界有快照(GDN 态只能从边界续)。
        let mut boundary = None;
        while keep > 0 {
            let bi = b_blocks + keep - 1;
            let k = owl_store::SnapKey::at_boundary(hit.hashes[bi]);
            if self.memory.state_locate(k).is_some() {
                boundary = Some((bi, k));
                break;
            }
            keep -= 1;
        }
        let Some((bi, _old_key)) = boundary else {
            owl_shared::log_info!(
                "img-evict",
                "leave-gap 后缀边界无快照:session={:#x} turn={} keep={} ⇒ 不吸收",
                turn.session_id,
                turn.id,
                keep
            );
            return Ok(None);
        };
        let new_tags = crate::img_evict::block_tags_pos(
            turn.prompt_ids.len(),
            page,
            &turn.img_spans,
            &turn.positions,
        );
        let mut cur = owl_store::ChainCursor::new();
        if a_blocks > 0 {
            cur.seed(a_blocks, hit.hashes[a_blocks - 1]);
        }
        let mut new_hashes: Vec<owl_store::ChainHash> = hit.hashes[..a_blocks].to_vec();
        let mut boundary_new: Option<owl_store::SnapKey> = None;
        let mut rekeyed = 0usize;
        let mut disk_ops: Vec<SnapDiskOp> = Vec::new();
        let mut snap_rekeys: Vec<ImageSnapRekey> = Vec::new();
        let mut drop_keys: Vec<owl_store::SnapKey> = Vec::new();
        for i in 0..keep {
            let lo = (a_blocks + i) * page;
            let h = cur
                .advance(
                    page,
                    &turn.prompt_ids[lo..],
                    a_blocks + i + 1,
                    new_tags.get(a_blocks + i..).unwrap_or(&[]),
                )
                .ok_or_else(|| ModelError::EngineInvariant {
                    what: format!("leave-gap:新链哈希推进失败(块 {})", a_blocks + i),
                })?;
            let k_old = owl_store::SnapKey::at_boundary(hit.hashes[b_blocks + i]);
            let k_new = owl_store::SnapKey::at_boundary(h);
            new_hashes.push(h);
            let tier = self.memory.state_locate(k_old);
            let dev_slot = self.device.dev.pool.snap_slot_of(k_old).is_some();
            let target = snap_rekey_target(tier, dev_slot);
            let ok = match target {
                RekeyTarget::Skip => false,
                other => {
                    if self.memory.bank.can_rekey_snap(k_old, k_new, dev_slot) {
                        match other {
                            RekeyTarget::Device | RekeyTarget::Host => {
                                snap_rekeys.push(ImageSnapRekey {
                                    old: k_old,
                                    new: k_new,
                                    target: other,
                                });
                            }
                            RekeyTarget::Disk => {
                                disk_ops.push(SnapDiskOp::Rekey {
                                    old: k_old,
                                    new: k_new,
                                });
                            }
                            RekeyTarget::Skip => unreachable!("Skip 已在分支外"),
                        }
                        true
                    } else {
                        false
                    }
                }
            };
            if ok {
                rekeyed += 1;
            } else if self.memory.state_locate(k_old).is_some() {
                drop_keys.push(k_old);
            }
            if b_blocks + i == bi {
                let pending_disk = disk_ops
                    .iter()
                    .any(|o| matches!(o, SnapDiskOp::Rekey { old, new } if *old == k_old && *new == k_new));
                let pending_rekey = snap_rekeys
                    .iter()
                    .any(|r| r.old == k_old && r.new == k_new);
                boundary_new = if self.memory.state_locate(k_new).is_some()
                    || pending_disk
                    || pending_rekey
                {
                    Some(k_new)
                } else {
                    None
                };
            }
        }
        // 前缀/后缀槽位:设备页直接持引用;宿主占位页记回灌清单(段边界
        // 由 `execute_begin` 搬到设备后再写块表)。**不能**在这里先 drop 旧链,
        // 否则宿主内容先被 evict,回灌必失败。
        let mut table = Vec::with_capacity(a_blocks + keep);
        let mut pending_loads: Vec<(usize, owl_store::ChainHash)> = Vec::new();
        for i in 0..a_blocks {
            let idx = table.len();
            match hit.slots[i] {
                Some(slot) => table.push(slot),
                None => {
                    table.push(PENDING_LOAD_PLACEHOLDER);
                    pending_loads.push((idx, hit.hashes[i]));
                }
            }
        }
        for i in 0..keep {
            let bi = b_blocks + i;
            let idx = table.len();
            match hit.slots[bi] {
                Some(slot) => table.push(slot),
                None => {
                    table.push(PENDING_LOAD_PLACEHOLDER);
                    pending_loads.push((idx, hit.hashes[bi]));
                }
            }
        }
        let cached_len = (a_blocks + keep) * page;
        let old_blocks = old.len() / page;
        let mut new_page_of = vec![None; old_blocks];
        for p in 0..a_blocks {
            new_page_of[p] = Some(p);
        }
        for i in 0..keep {
            new_page_of[b_blocks + i] = Some(a_blocks + i);
        }
        // 被删页/未复用页上的旧快照包含新 prefix 之外的 token，不能重挂。
        for p in 0..old_blocks {
            if new_page_of[p].is_none() {
                if let Some(h) = hit.hashes.get(p) {
                    let k = owl_store::SnapKey::at_boundary(*h);
                    if self.memory.state_locate(k).is_some() {
                        drop_keys.push(k);
                    }
                }
            }
        }
        let old_marked = old_spans.iter().filter(|s| s.evict).count();
        // **待释放旧链尾**（不是 free）：新表已持前缀/后缀引用；旧链从
        // 删点起的所有身份（被删图 + 未复用旧尾）在执行面回灌完成后摘掉
        // ⇒ 缓存不再站住这些槽。槽何时真正回收由 store/调度器决定。
        let release_chains: Vec<owl_store::ChainHash> =
            hit.hashes[a_blocks..hit.matched_blocks].to_vec();
        // 后缀恢复键必须在新链上；旧键 fallback 会让 GDN 恢复出“含被删图”
        // 的旧状态。没有新键 = 本 turn 不吸收删除，退回普通前缀复用/重建。
        let Some(restore_key) = boundary_new else {
            owl_shared::log_warn!(
                "img-evict",
                "leave-gap 不吸收:session={:#x} turn={} 后缀边界快照未能重挂到新链",
                turn.session_id,
                turn.id
            );
            return Ok(None);
        };
        owl_shared::log_info!(
            "img-evict",
            "leave-gap:session={:#x} turn={} 删 [{}, {})={} tok/{} 页 · 保留前缀 {} + 后缀 {} 页 / {} tok · 不改 K · 待释放旧链 {} 块 · 宿主回灌 {} 页 · 快照重挂 {} 条(盘待搬 {}) · marked={}",
            turn.session_id,
            turn.id,
            del.a,
            del.b,
            del.b - del.a,
            (del.b - del.a) / page,
            a_blocks,
            keep,
            cached_len,
            release_chains.len(),
            pending_loads.len(),
            rekeyed,
            disk_ops.len(),
            old_marked
        );
        Ok(Some(ImageLeaveGap {
            table,
            hashes: new_hashes,
            a: del.a,
            b: del.b,
            rekeyed,
            cached_len,
            tail_hash: cur.tail(),
            restore_key: Some(restore_key),
            snap_disk: disk_ops,
            snap_rekeys,
            pending_loads,
            release_chains,
            new_page_of,
            drop_keys,
        }))
    }

    /// **多段 leave-gap**（2026-11-13）：旧图分散在多个 tool result、整组被
    /// 新图替换。与单段相同：不转 K、不移动幸存 position；但保留**全部**
    /// 未被删的旧页（含两段之间的文本），不是只留首尾两截。
    ///
    /// 只有“旧图全部被删”的形态进入这里（`image_pad_law` 已校验客户端
    /// raw = 旧文本去掉所有旧图 + 新尾巴）；幸存页按旧顺序拼成新块表，
    /// 链身份从第一段删除处起重算，快照逐边界重挂。
    fn plan_image_leave_gap_multi(
        &mut self,
        turn: &crate::turn::Turn,
        plan: &crate::img_evict::DeletionPlan,
    ) -> Result<Option<ImageLeaveGap>> {
        owl_shared::log_info!(
            "img-evict",
            "multi 入口:session={:#x} turn={} ranges={:?}",
            turn.session_id,
            turn.id,
            plan.ranges
                .iter()
                .map(|r| (r.a, r.b, r.text_a, r.text_b))
                .collect::<Vec<_>>()
        );
        let page = self.device.page();
        if page == 0 || plan.ranges.is_empty() {
            return Ok(None);
        }
        let Some(first) = plan.first() else {
            return Ok(None);
        };
        let Some(last) = plan.last() else {
            return Ok(None);
        };
        if plan
            .ranges
            .windows(2)
            .any(|w| w[0].text_a >= w[1].text_a || w[0].text_b > w[1].text_a)
            || plan
                .ranges
                .iter()
                .any(|r| r.a >= r.b || r.a % page != 0 || r.b % page != 0)
        {
            owl_shared::log_warn!("img-evict", "multi 区间非法 ⇒ 不吸收");
            return Ok(None);
        }
        let (old, old_pos, old_spans, local_hit, tail_snap) = {
            let s = self.memory.session(turn.session_id)?;
            let local = s.local_chain_hit(page, s.tokens.len());
            (
                s.tokens.clone(),
                s.positions.clone(),
                s.img_spans.clone(),
                local,
                s.tail_snap,
            )
        };
        if old_pos.len() != old.len() || old.is_empty() {
            owl_shared::log_warn!(
                "img-evict",
                "多段 leave-gap 位置账不齐:session={:#x} turn={} old={} pos={} ⇒ 不吸收",
                turn.session_id,
                turn.id,
                old.len(),
                old_pos.len()
            );
            return Ok(None);
        }
        let old_blocks = old.len() / page;
        if old_blocks == 0 || last.b / page > old_blocks {
            owl_shared::log_warn!(
                "img-evict",
                "多段 leave-gap 跳过:session={:#x} turn={} old_blocks={} last_page={} ⇒ 不吸收",
                turn.session_id,
                turn.id,
                old_blocks,
                last.b / page
            );
            return Ok(None);
        }
        if first.a > turn.prompt_ids.len() || old[..first.a] != turn.prompt_ids[..first.a] {
            owl_shared::log_warn!(
                "img-evict",
                "多段 leave-gap 前缀不一致:session={:#x} turn={} a={} old={} raw={} ⇒ 不吸收",
                turn.session_id,
                turn.id,
                first.a,
                old.len(),
                turn.prompt_ids.len()
            );
            return Ok(None);
        }
        let (mut hit, _session_local) = match local_hit {
            Some(h) => (h, true),
            None => {
                let old_tags =
                    crate::img_evict::block_tags_pos(old.len(), page, &old_spans, &old_pos);
                let (h, _) = self.memory.bank.lookup_prefix_tagged(&old, &old_tags)?;
                (h, false)
            }
        };
        // **删除轮不能只看公共前缀**：滑窗删最老一张时，内容树只命中
        // 第一张图之前（3080: 66k/81k），但旧会话的 block_hashes 仍完整。
        // 用旧会话身份 + carrier 重建**整条旧链**的 hit，PageMap 才能把
        // 删除点之后的后缀映射到新链；否则只剩 66k 可复用，TTFT 10s。
        if hit.matched_blocks < old_blocks {
            if let Some(full) = self.full_session_chain_hit(turn.session_id, old_blocks)? {
                hit = full;
            }
        }
        // 同上：position 签名已保证身份安全，owner 只是历史登记者。
        if hit.matched_blocks < old_blocks || hit.hashes.len() < old_blocks {
            owl_shared::log_warn!(
                "img-evict",
                "多段 leave-gap 旧链不完整:session={:#x} turn={} old_blocks={} hit={} hashes={} local={} ⇒ 不吸收",
                turn.session_id,
                turn.id,
                old_blocks,
                hit.matched_blocks,
                hit.hashes.len(),
                _session_local
            );
            return Ok(None);
        }
        // **显式 PageMap**（2026-11-13 重写）：删除计划先编译成
        // `survivors[used]` + 快照恢复点；hashes/table/release 全部从这一份
        // 映射派生，长度天然一致，不再各自反推 `common_pages/used_len`。
        let mut survivor_tokens: Vec<u32> = Vec::with_capacity(old_blocks * page);
        let mut snap_pages: Vec<usize> = Vec::new();
        for b in 0..old_blocks {
            if !plan
                .ranges
                .iter()
                .any(|r| r.a / page <= b && b < r.b / page)
            {
                survivor_tokens.extend_from_slice(&old[b * page..(b + 1) * page]);
            }
            let key = owl_store::SnapKey::at_boundary(hit.hashes[b]);
            if self.snap_physically_present(key) {
                snap_pages.push(b);
            }
        }
        let common = survivor_tokens
            .iter()
            .zip(&turn.prompt_ids)
            .take_while(|(a, b)| a == b)
            .count();
        if common < survivor_tokens.len() {
            let lo = common.saturating_sub(16);
            let hi = (common + 32).min(survivor_tokens.len());
            let nlo = common.saturating_sub(16);
            let nhi = (common + 32).min(turn.prompt_ids.len());
            owl_shared::log_debug!(
                "img-evict",
                "多段 common 断点: common={} survivors={} turn={} old_win={:?} new_win={:?}",
                common,
                survivor_tokens.len(),
                turn.prompt_ids.len(),
                self.boot.tok.decode(&survivor_tokens[lo..hi]),
                self.boot.tok.decode(&turn.prompt_ids[nlo..nhi])
            );
        }
        // 尾锚点是否可用：键必须在账且可重挂。不可用则让 layout 选旧边界。
        let tail_old_idx = hit.matched_blocks.saturating_sub(1);
        let tail_old_key = tail_snap.or_else(|| {
            let key = owl_store::SnapKey::at_boundary(hit.hashes[tail_old_idx]);
            self.snap_physically_present(key).then_some(key)
        });
        let tail_usable = tail_old_key
            .map(|k| {
                self.snap_physically_present(k)
                    && snap_rekey_target(
                        self.memory.state_locate(k),
                        self.device.dev.pool.snap_slot_of(k).is_some(),
                    ) != RekeyTarget::Skip
            })
            .unwrap_or(false);
        owl_shared::log_info!(
            "img-evict",
            "layout 输入:session={:#x} turn={} old={} common={} snap_pages={:?} tail={} ranges={:?}",
            turn.session_id,
            turn.id,
            old_blocks,
            common,
            snap_pages,
            tail_usable,
            plan.ranges.iter().map(|r| (r.a, r.b)).collect::<Vec<_>>()
        );
        let Some(layout) = crate::img_evict::layout_multi_delete(
            old_blocks,
            page,
            &plan.ranges,
            common,
            &snap_pages,
            tail_usable,
        )
        .map_err(ModelError::Msg)?
        else {
            owl_shared::log_info!(
                "img-evict",
                "多段 leave-gap 无安全恢复点:session={:#x} turn={} old_blocks={} hit={} common={} survivors={} snap_pages={:?} tail_usable={} ⇒ 不吸收",
                turn.session_id,
                turn.id,
                old_blocks,
                hit.matched_blocks,
                common,
                survivor_tokens.len() / page,
                snap_pages,
                tail_usable
            );
            return Ok(None);
        };
        let used_len = layout.used_pages;
        let first_deleted_page = layout.first_changed_page;
        owl_shared::log_info!(
            "img-evict",
            "layout 结果:session={:#x} turn={} used={} first_changed={} target={} restore={:?} survivors={:?}..",
            turn.session_id,
            turn.id,
            used_len,
            first_deleted_page,
            layout.target_pages,
            layout.restore,
            &layout.survivors[..layout.survivors.len().min(8)]
        );
        let new_tags = crate::img_evict::block_tags_pos(
            turn.prompt_ids.len(),
            page,
            &turn.img_spans,
            &turn.positions,
        );
        // 新链身份：第一段删除之前沿用旧 hash；之后按新 prompt 页重算。
        let prefix_pages = layout.hash_prefix_pages();
        let mut hashes: Vec<owl_store::ChainHash> = hit.hashes[..prefix_pages].to_vec();
        let mut cur = owl_store::ChainCursor::new();
        if prefix_pages > 0 {
            cur.seed(prefix_pages, hit.hashes[prefix_pages - 1]);
        }
        for new_idx in layout.hash_recompute_pages() {
            let lo = new_idx * page;
            let h = cur
                .advance(
                    page,
                    &turn.prompt_ids[lo..],
                    new_idx + 1,
                    new_tags.get(new_idx..).unwrap_or(&[]),
                )
                .ok_or_else(|| ModelError::EngineInvariant {
                    what: format!("多段 leave-gap:新链哈希推进失败(块 {new_idx})"),
                })?;
            hashes.push(h);
        }
        debug_assert_eq!(hashes.len(), used_len, "PageMap:hashes 必须与表等长");

        // 表 + 快照重挂：只处理 used_len 以内的幸存页；旧链尾在 release_chains。
        let mut table = Vec::with_capacity(used_len);
        let mut pending_loads: Vec<(usize, owl_store::ChainHash)> = Vec::new();
        let mut snap_disk: Vec<SnapDiskOp> = Vec::new();
        let mut snap_rekeys: Vec<ImageSnapRekey> = Vec::new();
        let mut rekeyed = 0usize;
        let mut drop_keys: Vec<owl_store::SnapKey> = Vec::new();
        let restore_key = owl_store::SnapKey::at_boundary(hashes[used_len - 1]);
        // 恢复点快照不能被下面的“幸存页逐边界重挂”提前改键；否则最后
        // 再找旧键时已不在账（`target=Skip`），小图删除永远回退。
        let restore_old_key = match layout.restore {
            crate::img_evict::GapRestore::TailSnapshot => tail_old_key,
            crate::img_evict::GapRestore::OldBoundary(old_page) => {
                Some(owl_store::SnapKey::at_boundary(hit.hashes[old_page]))
            }
        };
        owl_shared::log_info!(
            "img-evict",
            "restore 计划:session={:#x} turn={} new={:?} old={:?} old_tier={:?} old_slot={} used={}",
            turn.session_id,
            turn.id,
            restore_key,
            restore_old_key,
            restore_old_key.and_then(|k| self.memory.state_locate(k)),
            restore_old_key
                .map(|k| self.device.dev.pool.snap_slot_of(k).is_some())
                .unwrap_or(false),
            used_len
        );
        for new_idx in 0..used_len {
            let old_idx = layout.survivors[new_idx];
            match hit.slots[old_idx] {
                Some(slot) => table.push(slot),
                None => {
                    table.push(PENDING_LOAD_PLACEHOLDER);
                    pending_loads.push((new_idx, hit.hashes[old_idx]));
                }
            }
            if new_idx >= first_deleted_page {
                let old_key = owl_store::SnapKey::at_boundary(hit.hashes[old_idx]);
                if Some(old_key) == restore_old_key {
                    owl_shared::log_debug!(
                        "img-evict",
                        "rekey 跳过恢复点:turn={} new_idx={} old_idx={} key={:?}",
                        turn.id,
                        new_idx,
                        old_idx,
                        old_key
                    );
                    continue;
                }
                let new_key = owl_store::SnapKey::at_boundary(hashes[new_idx]);
                let tier = self.memory.state_locate(old_key);
                let dev_slot = self.device.dev.pool.snap_slot_of(old_key).is_some();
                let target = if self.snap_physically_present(old_key) {
                    snap_rekey_target(tier, dev_slot)
                } else {
                    RekeyTarget::Skip
                };
                owl_shared::log_debug!(
                    "img-evict",
                    "rekey 尝试:turn={} new_idx={} old_idx={} old={:?} new={:?} tier={:?} target={:?}",
                    turn.id,
                    new_idx,
                    old_idx,
                    old_key,
                    new_key,
                    tier,
                    target
                );
                let ok = match target {
                    RekeyTarget::Skip => false,
                    other if self.memory.bank.can_rekey_snap(old_key, new_key, dev_slot) => {
                        match other {
                            RekeyTarget::Device | RekeyTarget::Host => {
                                snap_rekeys.push(ImageSnapRekey {
                                    old: old_key,
                                    new: new_key,
                                    target: other,
                                });
                            }
                            RekeyTarget::Disk => {
                                snap_disk.push(SnapDiskOp::Rekey {
                                    old: old_key,
                                    new: new_key,
                                });
                            }
                            RekeyTarget::Skip => unreachable!("Skip 已在分支外"),
                        }
                        true
                    }
                    _ => false,
                };
                if ok {
                    rekeyed += 1;
                } else if self.memory.state_locate(old_key).is_some() {
                    drop_keys.push(old_key);
                }
            }
        }
        // 恢复点通常不在新链的最后一个幸存块上：把它重挂到新边界。
        let restore_present = self.memory.state_locate(restore_key).is_some()
            || snap_rekeys.iter().any(|r| r.new == restore_key)
            || snap_disk.iter().any(|o| matches!(o, SnapDiskOp::Rekey { new, .. } if *new == restore_key));
        if !restore_present {
            // `layout` 已保证恢复点存在；走到这里还没有 = 账/计划分叉。
            let old_key = restore_old_key.ok_or_else(|| ModelError::EngineInvariant {
                what: "多段 leave-gap:恢复点缺失但 layout 声称可用".into(),
            })?;
            let dev_slot = self.device.dev.pool.snap_slot_of(old_key).is_some();
            let target = if self.snap_physically_present(old_key) {
                snap_rekey_target(self.memory.state_locate(old_key), dev_slot)
            } else {
                RekeyTarget::Skip
            };
            let ok = match target {
                RekeyTarget::Skip => false,
                other if self.memory.bank.can_rekey_snap(old_key, restore_key, dev_slot) => {
                    match other {
                        RekeyTarget::Device | RekeyTarget::Host => {
                            snap_rekeys.push(ImageSnapRekey {
                                old: old_key,
                                new: restore_key,
                                target: other,
                            });
                        }
                        RekeyTarget::Disk => {
                            snap_disk.push(SnapDiskOp::Rekey {
                                old: old_key,
                                new: restore_key,
                            });
                        }
                        RekeyTarget::Skip => unreachable!("Skip 已在分支外"),
                    }
                    true
                }
                _ => false,
            };
            if !ok {
                owl_shared::log_warn!(
                    "img-evict",
                    "多段 leave-gap 恢复键重挂失败:session={:#x} turn={} old={:?} new={:?} target={:?} old_tier={:?} new_tier={:?} slot={} ⇒ 不吸收",
                    turn.session_id,
                    turn.id,
                    old_key,
                    restore_key,
                    target,
                    self.memory.state_locate(old_key),
                    self.memory.state_locate(restore_key),
                    dev_slot
                );
                return Ok(None);
            }
            rekeyed += 1;
        }
        let cached_len = used_len * page;
        let old_blocks = old.len() / page;
        let mut new_page_of = vec![None; old_blocks];
        for (new_page, old_page) in layout.survivors.iter().copied().enumerate() {
            if old_page < old_blocks {
                new_page_of[old_page] = Some(new_page);
            }
        }
        for p in 0..old_blocks {
            if new_page_of[p].is_none() {
                if let Some(h) = hit.hashes.get(p) {
                    let k = owl_store::SnapKey::at_boundary(*h);
                    if self.memory.state_locate(k).is_some() {
                        drop_keys.push(k);
                    }
                }
            }
        }
        let release_chains: Vec<owl_store::ChainHash> =
            hit.hashes[first_deleted_page..old_blocks].to_vec();
        let tail_hash = hashes[used_len - 1];
        let recomputed = layout.hash_recompute_pages().len();
        owl_shared::log_info!(
            "img-evict",
            "多段 leave-gap:session={:#x} turn={} 删 {} 段 / 旧图全换 · 保留 {} 页 / {} tok · 新链重算 {} 页 · 快照重挂 {} 条 · 恢复点 {:?} · 待释放旧链 {} 块",
            turn.session_id,
            turn.id,
            plan.ranges.len(),
            used_len,
            cached_len,
            recomputed,
            rekeyed,
            layout.restore,
            release_chains.len(),
        );
        Ok(Some(ImageLeaveGap {
            table,
            hashes,
            a: first.a,
            b: last.b,
            rekeyed,
            cached_len,
            tail_hash,
            restore_key: Some(restore_key),
            snap_disk,
            snap_rekeys,
            pending_loads,
            release_chains,
            new_page_of,
            drop_keys,
        }))
    }

    /// **删除后的 v4 快照布局重映射**（纯 host 决策）。
    ///
    /// 图像 leave-gap 会压缩 token 坐标：旧 `msg_snaps/keys` 不能按 offset
    /// 直接沿用。这里把幸存页上的旧布局点映射到新坐标，并重新跑
    /// `plan_snap_layout`；被删页/未重挂的旧键进 `drop`，由 apply 统一释放。
    #[allow(clippy::type_complexity)] // 快照布局重挂的四列账
    fn remap_snap_layout_after_delete(
        &mut self,
        d: &ImageLeaveGap,
        turn: &crate::turn::Turn,
    ) -> Result<(
        Vec<usize>,
        Vec<owl_store::SnapRole>,
        Vec<Option<owl_store::SnapKey>>,
        std::collections::BTreeSet<owl_store::SnapKey>,
    )> {
        let page = self.device.page();
        let (old_points, old_keys, old_tail) = {
            let s = self.memory.session(turn.session_id)?;
            (
                s.msg_snaps.clone(),
                s.msg_snap_keys.clone(),
                s.tail_at.zip(s.tail_snap),
            )
        };
        let mut candidates = crate::msg_boundary::message_snap_points(
            &turn.prompt_ids,
            &self.boot.msg_open_ids,
            page,
        );
        let prompt_end = turn.prompt_ids.len() / page * page;
        if prompt_end > 0 {
            candidates.push(prompt_end);
            // 与 submit 同律：保留尾块前一页，防 append 改写最后一页。
            if prompt_end > page {
                candidates.push(prompt_end - page);
            }
        }
        candidates.extend(turn.evict_snaps.iter().copied());
        candidates.push(d.cached_len);
        let mut key_by_at: std::collections::BTreeMap<usize, owl_store::SnapKey> =
            std::collections::BTreeMap::new();
        let mut mapped_keys: Vec<owl_store::SnapKey> = Vec::new();
        let mut drop: std::collections::BTreeSet<owl_store::SnapKey> =
            std::collections::BTreeSet::new();
        // **三层衔接：Disk rekey 是延迟 I/O 票**（execute_snap_disk_ops 在
        // begin 前才真正 rename + state rekey）。布局重映射发生在此之前，
        // 不能只查 `state_locate(new_key)`：那会让新键被当成不存在、
        // restore 键被过滤成 None，随后 `cached_len > 0` 却无恢复点。
        // 这里把 pending rekey 的 old→new 同时视为“新链在场”，并在
        // 回写角色/会话 holder 时操作旧键（disk commit 会把整条账搬到新键）。
        let mut pending_old_by_new: std::collections::BTreeMap<
            owl_store::SnapKey,
            owl_store::SnapKey,
        > = std::collections::BTreeMap::new();
        let mut pending_old_keys: std::collections::BTreeSet<owl_store::SnapKey> =
            std::collections::BTreeSet::new();
        for op in &d.snap_disk {
            let SnapDiskOp::Rekey { old, new } = op;
            pending_old_by_new.insert(*new, *old);
            pending_old_keys.insert(*old);
        }
        let on_chain_present = |key: owl_store::SnapKey| {
            self.memory.state_locate(key).is_some() || pending_old_by_new.contains_key(&key)
        };
        // 幸存页上的**全部持久快照**（含不在 msg_snaps 里的图前硬锚点）也纳入
        // 新布局；否则它们会在删除后变成无 L1 指针的孤儿，继续占会话配额。
        for new_page in d.new_page_of.iter().copied() {
            let Some(new_page) = new_page else { continue };
            let Some(h) = d.hashes.get(new_page) else {
                continue;
            };
            let new_at = new_page * page;
            let new_key = owl_store::SnapKey::at_boundary(*h);
            if self.memory.bank.snap_durability(new_key) != Some(owl_store::SnapDurability::Durable)
            {
                continue;
            }
            candidates.push(new_at);
            key_by_at.insert(new_at, new_key);
            mapped_keys.push(new_key);
        }
        for (at, key) in old_points.iter().copied().zip(old_keys.iter().copied()) {
            let old_page = at / page;
            let Some(new_page) = d.new_page_of.get(old_page).copied().flatten() else {
                if let Some(k) = key {
                    drop.insert(k);
                }
                continue;
            };
            let Some(h) = d.hashes.get(new_page) else {
                if let Some(k) = key {
                    drop.insert(k);
                }
                continue;
            };
            let new_at = new_page * page;
            let new_key = owl_store::SnapKey::at_boundary(*h);
            candidates.push(new_at);
            if on_chain_present(new_key) {
                key_by_at.insert(new_at, new_key);
                mapped_keys.push(new_key);
            } else if let Some(k) = key {
                drop.insert(k);
            }
        }
        if let Some((old_at, old_key)) = old_tail {
            let old_page = old_at / page;
            if let Some(new_page) = d.new_page_of.get(old_page).copied().flatten() {
                if let Some(h) = d.hashes.get(new_page) {
                    let new_at = new_page * page;
                    let new_key = owl_store::SnapKey::at_boundary(*h);
                    candidates.push(new_at);
                    if on_chain_present(new_key) {
                        key_by_at.insert(new_at, new_key);
                        mapped_keys.push(new_key);
                    } else {
                        drop.insert(old_key);
                    }
                }
            } else {
                drop.insert(old_key);
            }
        }
        if let Some(k) = d.restore_key {
            // 只认新链边界：单段旧实现可能 fallback 到旧 key，不能写回会话。
            let on_new_chain = d
                .hashes
                .iter()
                .any(|h| owl_store::SnapKey::at_boundary(*h) == k);
            if on_new_chain && on_chain_present(k) {
                key_by_at.insert(d.cached_len, k);
                mapped_keys.push(k);
            } else {
                drop.insert(k);
            }
        }
        let layout = {
            // **树形布局（账本唯一产地）**：删除后坐标已重映射，分叉边界与
            // 必需恢复边界的补位/超 cap victim 全部由 store 决定。
            let tail_at = turn.prompt_ids.len() / page * page;
            self.memory.bank.plan_snap_layout_with_required(
                turn.session_id,
                page,
                tail_at,
                d.cached_len,
                &candidates,
                d.cached_len,
            )
        };
        let mut keys: Vec<Option<owl_store::SnapKey>> = layout
            .points
            .iter()
            .map(|at| key_by_at.get(at).copied())
            .collect();
        // 角色也要回写 store：删除后 offset 变了，旧 Tail 可能变 History，
        // 只改会话字段会让淘汰序继续用旧角色。
        for i in 0..keys.len() {
            let Some(k) = keys[i] else { continue };
            let probe_key = pending_old_by_new.get(&k).copied().unwrap_or(k);
            if !self.memory.bank.reclassify_snap_for_session(
                turn.session_id,
                probe_key,
                layout.roles[i],
            ) {
                keys[i] = None;
            }
        }
        let keep: std::collections::BTreeSet<owl_store::SnapKey> =
            keys.iter().flatten().copied().collect();
        for k in mapped_keys {
            if !keep.contains(&k) {
                drop.insert(k);
            }
        }
        for k in old_keys.iter().flatten().copied() {
            if !keep.contains(&k) {
                drop.insert(k);
            }
        }
        if let Some((_, k)) = old_tail {
            if !keep.contains(&k) {
                drop.insert(k);
            }
        }
        for k in d.drop_keys.iter().copied() {
            drop.insert(k);
        }
        // **恢复点/新布局保留的键绝不能被 drop**：image delete 的
        // `d.drop_keys` 是删除候选，但若同一内容身份已被 restore 点或
        // 新布局重新选中，它必须保留。否则 `apply_image_leave_gap` 会把
        // 恢复点自己丢掉，begin 立刻撞“快照不在账”（2026-12-01 3080）。
        drop.retain(|k| !keep.contains(k) && !pending_old_keys.contains(k));
        Ok((layout.points, layout.roles, keys, drop))
    }

    /// leave-gap 删除计划的落账(表/游标/token/位置账);设备半只做盘快照收尾。
    // 结构性豁免(2026-11-02 clippy 清理):
    //   clippy::type_complexity —— 类型面 = 派发/表项签名,别名会挡住可读性
    #[allow(clippy::type_complexity)]
    fn apply_image_leave_gap(
        &mut self,
        d: ImageLeaveGap,
        turn: &mut crate::turn::Turn,
    ) -> Result<(
        usize,
        Option<owl_store::SnapKey>,
        Vec<(usize, owl_store::ChainHash)>,
        Option<ImageExec>,
    )> {
        let page = self.device.page();
        // 执行 plan 阶段算好的设备/宿主快照重挂票；plan 本身零副作用。
        let mut applied_rekeys: Vec<&ImageSnapRekey> = Vec::new();
        for op in &d.snap_rekeys {
            let ok = match op.target {
                RekeyTarget::Device => self.rekey_snap_on_device(op.old, op.new)?,
                RekeyTarget::Host => self.memory.rekey_snap(op.old, op.new),
                RekeyTarget::Disk | RekeyTarget::Skip => false,
            };
            if !ok {
                for prev in applied_rekeys.iter().rev().copied() {
                    match prev.target {
                        RekeyTarget::Device => {
                            if let Err(e) = self.rekey_snap_on_device(prev.new, prev.old) {
                                owl_shared::log_error!(
                                    "store-rollback",
                                    "leave-gap 快照重挂回滚再失败(设备 {:?}→{:?}): {e}",
                                    prev.new,
                                    prev.old
                                );
                            }
                        }
                        RekeyTarget::Host => {
                            if !self.memory.rekey_snap(prev.new, prev.old) {
                                owl_shared::log_error!(
                                    "store-rollback",
                                    "leave-gap 快照重挂回滚再失败(宿主 {:?}→{:?})",
                                    prev.new,
                                    prev.old
                                );
                            }
                        }
                        RekeyTarget::Disk | RekeyTarget::Skip => {}
                    }
                }
                return Err(ModelError::EngineInvariant {
                    what: format!(
                        "leave-gap 快照重挂失败:session={:#x} turn={} old={:?} new={:?} target={:?}",
                        turn.session_id, turn.id, op.old, op.new, op.target
                    ),
                });
            }
            applied_rekeys.push(op);
        }
        let remap = self.remap_snap_layout_after_delete(&d, turn);
        let (snap_points, snap_roles, snap_keys, snap_drop) = match remap {
            Ok(v) => v,
            Err(e) => {
                for prev in applied_rekeys.iter().rev().copied() {
                    match prev.target {
                        RekeyTarget::Device => {
                            if let Err(re) = self.rekey_snap_on_device(prev.new, prev.old) {
                                owl_shared::log_error!(
                                    "store-rollback",
                                    "leave-gap 布局失败后回滚设备重挂再失败: {re}"
                                );
                            }
                        }
                        RekeyTarget::Host => {
                            if !self.memory.rekey_snap(prev.new, prev.old) {
                                owl_shared::log_error!(
                                    "store-rollback",
                                    "leave-gap 布局失败后回滚宿主重挂再失败"
                                );
                            }
                        }
                        RekeyTarget::Disk | RekeyTarget::Skip => {}
                    }
                }
                return Err(e);
            }
        };
        // 只认新链上的 restore key；旧链 fallback 不得写回会话。
        let restore_key = d
            .restore_key
            .filter(|k| snap_keys.iter().flatten().any(|x| x == k));
        let mut last_actual: Option<(usize, owl_store::SnapKey)> = None;
        for i in (0..snap_keys.len()).rev() {
            if let Some(k) = snap_keys[i] {
                last_actual = Some((snap_points[i], k));
                break;
            }
        }
        // **中途落账也必须自洽**：Abort 不会再 commit_turn；pad/spans 若仍
        // 指向被截掉的后缀，下一轮 unpad 会 400。
        let (spans, pads) =
            crate::img_evict::ledger_prefix(&turn.img_spans, &turn.img_pads, d.cached_len);
        // 引用的语义提交：plan 只带槽号，apply 在 commit 前统一 incref；
        // commit 失败则按已加引用逐槽 decref，绝不在 plan 失败路径漏引用。
        let table_slots: Vec<u32> = d
            .table
            .iter()
            .copied()
            .filter(|s| !owl_store::is_host_placeholder(*s))
            .collect();
        for slot in &table_slots {
            self.memory.bank.incref_slot(*slot)?;
        }
        let commit = self.memory.bank.commit_image_gap(
            turn.session_id,
            owl_store::ImageGapCommit {
                block_hashes: d.hashes,
                tokens: turn.prompt_ids[..d.cached_len].to_vec(),
                block_table: d.table,
                positions: turn.positions[..d.cached_len].to_vec(),
                img_spans: spans,
                pads,
                prompt_boundary: d.cached_len,
                page,
                tail_hash: d.tail_hash,
                msg_snaps: snap_points.clone(),
                msg_snap_roles: snap_roles.clone(),
                msg_snap_keys: snap_keys.clone(),
                tail_snap: last_actual.map(|(_, k)| k),
                tail_at: last_actual.map(|(at, _)| at),
            },
        );
        if let Err(e) = commit {
            for slot in &table_slots {
                if let Err(de) = self.memory.bank.decref_slot(*slot) {
                    owl_shared::log_error!(
                        "store-rollback",
                        "leave-gap commit 失败后槽引用回滚再失败(slot {slot}): {de}"
                    );
                }
            }
            return Err(e);
        }
        // 删除页/未重挂快照：旧身份已不属于新链，整体释放（设备槽 + 宿主/盘 + 账）。
        let mut dropped = 0usize;
        for key in snap_drop {
            if self.memory.state_locate(key).is_none() {
                continue;
            }
            self.memory
                .release_snap_for_session(&mut self.device, turn.session_id, key)?;
            dropped += 1;
        }
        if dropped > 0 {
            owl_shared::metrics::with_metrics_store(|m| {
                m.counter_add(
                    "snap.image_delete.evicted",
                    dropped as u64,
                    file!(),
                    line!(),
                );
            });
        }
        turn.msg_snaps = snap_points;
        turn.msg_snap_roles = snap_roles;
        turn.msg_snap_keys = snap_keys;
        self.telemetry.img_evict.absorbed += 1;
        self.telemetry.img_evict.last = Some(crate::running::ImgEvictTrace {
            a: d.a,
            b: d.b,
            keep_blocks: d.cached_len / page - d.a / page,
            rekeyed: d.rekeyed,
        });
        owl_shared::counter_add!("image_evict.blocks_released", d.release_chains.len() as u64);
        Ok((
            d.cached_len,
            restore_key,
            d.pending_loads,
            Some(ImageExec {
                snap_disk: d.snap_disk,
                release_chains: d.release_chains,
            }),
        ))
    }

    /// **前缀复用面决策**(自 `start_one` 抽出的纯 host 段;2026-10-23)。
    ///
    /// 返回 `(cached_len, restore_key, pending_loads)`。行为逐字节不变 ——
    /// 抽出来只是为了让「前缀无感删除」能在它**之前**短路(删除路径自己取链)。
    // 结构性豁免(2026-11-02 clippy 清理):
    //   clippy::type_complexity —— 类型面 = 派发/表项签名,别名会挡住可读性
    #[allow(clippy::type_complexity)]
    fn plan_prefix_reuse(
        &mut self,
        turn: &crate::turn::Turn,
    ) -> Result<(
        usize,
        Option<owl_store::SnapKey>,
        Vec<(usize, owl_store::ChainHash)>,
        Option<LazySeed>,
    )> {
        let paged = self.device.paged();
        let page = self.device.page1();
        // 纯 attention（无 GDN/线性注意力状态）不需要边界快照；
        // 这是 Spark-X2.6 这类 dense 模型前缀复用的唯一前提。
        let state_free = self.memory.bank.state_free();
        let debug = self.boot.cfg.knobs.probes.debug;
        let snap_used = self.device.snap_used();
        let snap_cap = self.device.snap_capacity();
        let nb = self.device.pool_nb().max(1);
        let prefill_chunk = self.boot.cfg.prefill_chunk;
        let lazy_stage_knob =
            self.boot.cfg.knobs.kvmem_virtualization && self.boot.cfg.knobs.select_partial;
        let sink_knob = self.boot.cfg.knobs.select_sink;
        let recent_knob = self.boot.cfg.knobs.select_recent;
        if !paged {
            return plan_fresh(&mut self.memory, turn);
        }
        // 前缀缓存匹配(先匹配后释放旧链;内容寻址 = 跨会话)。
        // tags/session_tags 与 session_prefix_hit 的组装全部由 store 钩子完成。
        let owl_store::SessionPrefixHit {
            hit,
            recall,
            positioned,
            common: _,
        } = self.memory.bank.turn_prefix_candidate(
            turn.session_id,
            turn.id,
            &turn.prompt_ids,
            &turn.img_spans,
            &turn.positions,
            turn.positions_gap,
            page,
        )?;
        // 跨会话不再按 owner 一票否决：position 签名已在块身份里；
        // 紧凑链与 gapped 链不会命中同一条。
        // S3-3b:宿主承载格(内容在 host)不再整条拒 —— 占位 + 记进
        // `pending_loads`,由 `execute_begin` 在段边界回灌(真槽写回,
        // 必须在 `write_bt` 之前换掉)。
        let (matched_raw, hashes) = (hit.matched_blocks, hit.hashes.clone());
        let mut chain: Vec<u32> = Vec::with_capacity(hit.slots.len());
        let mut pending_loads: Vec<(usize, owl_store::ChainHash)> = Vec::new();
        for (i, (slot, h)) in hit.slots.iter().zip(&hashes).enumerate() {
            match slot {
                Some(s) => chain.push(*s),
                None => {
                    chain.push(PENDING_LOAD_PLACEHOLDER);
                    pending_loads.push((i, *h));
                }
            }
        }
        if debug {
            // 在场性 = **store 的层账**(设备/宿主都算);层号一并打出。
            // 头尾都要看(2026-10-19):复用面只认**最靠近链头**的在场面 ⇒
            // "前 4 全 '-'"曾把"链头那张缺位"误读成"全丢";故头 4 + 尾 6。
            let tier_of = |h: &owl_store::ChainHash| match self.memory.bank.snap_boundary_tier(*h) {
                Some(owl_store::Tier::Gpu) => "dev",
                Some(owl_store::Tier::Host) => "host",
                Some(owl_store::Tier::Disk) => "disk",
                None => "-",
            };
            let head: Vec<&str> = hashes.iter().take(4).map(tier_of).collect();
            let tail: Vec<&str> = hashes.iter().rev().take(6).rev().map(tier_of).collect();
            owl_shared::log_debug!(
                    "dbg prefix",
                    "match = {matched_raw} blocks / chain = {chain:?} · snap_used={}/{} 边界在场 头4={head:?} 尾6={tail:?}",
                    snap_used,
                    snap_cap
                );
        }
        // 裁剪(末块对齐 + 快照在场)= **单源** `reuse_face`
        // (需求驱动保洁 §12.4 用同一份算式,不许各算一份)
        let (m_raw, _dev) = self
            .memory
            .bank
            .reuse_face(&hit, &recall, turn.prompt_ids.len(), page);
        // ── **超卖档的命中面上限**(2026-10-27 立案并修) ──
        //
        // 命中的**宿主块**要在 `execute_begin` 里**全量回灌**进设备(占位符
        // 换成真槽,`write_bt` 之前必须换掉)⇒ 命中面一旦超过设备池容量,
        // 回灌阶段必 `Exhausted`。
        //
        // 实测:池 1492 槽 / 48k prompt(=1500 块) 的**第二次**请求
        // (前缀缓存全命中)必 `500 / 槽池耗尽(共 1492 槽,无自由槽)`;
        // 第一次能跑是因为新算的块可以边算边沉,而回灌的块**全在视图
        // 工作集里**、不可再沉。⇒ 命中面必须预留出"本 turn 还要新算的
        // chunk + 工作集"的槽,尾部重算。
        //
        // 非超卖档(`pool ≥ ctx`)cap 恒大于链长 ⇒ 本段自动不生效。
        let cap = nb;
        // **余量单源**（`sched_policy::reclaim_margin`）—— 与懒沉同一份算式。
        // 旧式额外把 `workspace_per_req` 也扣进来，是 P1-2 的一半：命中面
        // 被白砍（实测 `ws=32768` 档 22.9k prompt：716 → 256 块，6.5k token
        // 白重算）。工作集是命中面的子集，不该再扣第二遍。
        let reserve = crate::sched_policy::reclaim_margin(prefill_chunk.div_ceil(page));
        let max_hit = cap.saturating_sub(reserve).max(1);
        // **懒回灌（W3, 2026-10-28）**：虚拟化档（`select_decode && select_partial`）
        // 下命中面**不再按池容量裁剪**。
        //
        // 旧口径（保留给非虚拟化档）：命中块必须在 `execute_begin` **全量**回灌，
        // 回灌块全在视图工作集里、不可再沉 ⇒ 命中面一旦超池必 `Exhausted`
        // ⇒ 只能裁到 `池 − 余量`，尾部整段重算（111k 会话每轮重算 38.6k tok，
        // TTFT 44 s；参照实现在同形状下 1.2 s —— 差距全在这里）。
        //
        // 新口径：回灌只给 **sink + recent 窗**（保底续写连续性），其余命中块
        // 在会话链上留 `PENDING_LOAD_PLACEHOLDER`，由**视图**选择 + `reconcile`
        // 按需 stage-in（稳态 `select_partial` 本来就有洞，沿同一条路）。
        let lazy_stage = lazy_stage_knob;
        // **复用面口径留痕**(2026-11-01 P1 收尾):裁到了多少 / 为什么裁,
        // 是"重启后召回面腰斩"这类问题唯一的第一手事实(原来只有 cap 时打一行)。
        owl_shared::log_info!(
            "kvmem",
            "复用面:matched={matched_raw} m_raw={m_raw} 池cap={cap} 余量={reserve} \
                 max_hit={max_hit} lazy_stage={lazy_stage} state_free={state_free} 尾快照层={:?}",
            recall.snap_tier
        );
        // 起点分配目标 = **整条 prompt**（非虚拟化档；`start_target` 同源）。
        // 若命中面 + 尾部新写仍装得下整条 prompt，就不该按 `max_hit` 裁：
        // `max_hit` 的 `reserve` 是给「命中面之外还要新写一个完整 chunk」留的，
        // 但 32k 满池命中时新写只有末页几十个 token（Spark 实测：1009 块命中、
        // target 1010、free 1，裁到 984 后反而要 26 个新槽 ⇒ 启动失败）。
        // 只有 target 本身超过池容量（测试小池/超卖）才需要裁。
        let prompt_pages = turn.prompt_ids.len().div_ceil(page);
        let m =
            if crate::sched_policy::prefix_hit_needs_cap(
                lazy_stage,
                m_raw,
                max_hit,
                prompt_pages,
                cap,
            ) {
                // 裁完还要**向下对齐到有快照的边界** —— `cached_len` 与 GDN 态
                // 必须成对:`restore_snap` 拿不到快照会响亮失败,而不是静默错值。
                // (锚点节奏 = 每 `SNAP_EVERY` 个 chunk + 末边界 + msg 边界。)
                let mut m = max_hit;
                if !state_free {
                    while m > 0 && self.memory.bank.snap_boundary_tier(hashes[m - 1]).is_none() {
                        m -= 1;
                    }
                }
                owl_shared::log_warn!(
                "kvmem",
                "前缀命中面 {m_raw} 块 > 池可容 {max_hit}(池 {cap} 槽 − 新写/工作集 {reserve}) \
                     ⇒ 裁到 {m} 块({};自 {max_hit} 回退 {}),尾部重算",
                if state_free { "无状态模型，不需要快照边界" } else { "对齐全场快照" },
                max_hit.saturating_sub(m)
            );
                owl_shared::counter_inc!("kvmem.prefix.hit_capped");
                m
            } else {
                m_raw
            };
        if m == 0 {
            // 裁到零 = 没有可用复用面 ⇒ 走全新链(语义与零命中一致)
            return plan_fresh(&mut self.memory, turn);
        }
        if debug {
            // 裁剪结果 = 复用面真值(块);页对齐后 = 可复用 token 数
            let found = if state_free {
                "state-free"
            } else if m > 0 {
                match self.memory.bank.snap_boundary_tier(hashes[m - 1]) {
                    Some(owl_store::Tier::Gpu) => "dev",
                    Some(owl_store::Tier::Host) => "host",
                    _ => "?",
                }
            } else {
                "(无)"
            };
            owl_shared::log_debug!(
                "dbg prefix",
                "复用面 m={m}/{matched_raw} 块(= {} tok)/ 落在边界层={found}",
                m * page
            );
        }
        if positioned {
            owl_shared::log_info!(
                "img-evict",
                "leave-gap 复用:session={:#x} turn={} prompt={} matched={} m={} tail_snap={:?}",
                turn.session_id,
                turn.id,
                turn.prompt_ids.len(),
                matched_raw,
                m,
                recall.snap_tier
            );
        }
        // 驻留块引用由 `commit_session_prefix` 统一建立：调用方不再
        // 同时持有会话表/KV 块账房，避免“先 incref 后忘 release”的半账。
        // ── **待回灌清单 = 起点视图要读的那一小批**（W3）──
        //
        // 视图口径（与 `past_view_of`/`view_pages_at` 逐字同源）：
        //   页链 = sink 块 ++ 链[recall_pos..=pos]（tail）
        //   len  = sink_tokens + (pos+1 − recall_pos)
        // ⇒ 设备必须驻留的只有：**sink 块** + **recent 窗**（tail 的前半）。
        // 命中面里其余块全留占位符，由首次边界召回后的 `reconcile` 按选择面
        // stage-in（既有路径，不需要新机制）。
        let lazy = if lazy_stage && m * page > 3 * page {
            let sink_blocks = sink_knob.min(m);
            // recent 窗：sink/recent 旋钮的块口径，再抬到**参照实现同量级**
            // （1024 tok）—— 太小会让"续写连续性"的尾部过低。
            let recent_tokens = (recent_knob * page).max(1024).min(m * page);
            let recent_lo = (m * page).saturating_sub(recent_tokens) / page;
            let mut view_blocks: Vec<owl_store::ChainHash> =
                Vec::with_capacity(sink_blocks + m - recent_lo);
            view_blocks.extend_from_slice(&hashes[..sink_blocks]);
            view_blocks.extend_from_slice(&hashes[recent_lo..m]);
            Some(LazySeed {
                sink_blocks,
                recent_tokens,
                cached_len: m * page,
                blocks: view_blocks,
            })
        } else {
            None
        };
        match lazy.clone() {
            Some(seed) => {
                // 只保留 sink + recent 窗的待回灌项；其余本轮不进设备。
                let recent_lo = seed.cached_len.saturating_sub(seed.recent_tokens) / page;
                // 判据单源 = `sched_policy::lazy_pending_keep`（**含上界
                // `i < m`**：`m` 可能被裁到有快照的边界 ⇒ 命中清单尾部那些
                // 不在本 turn 块表里的块绝不能被回灌）。
                let before = pending_loads.len();
                pending_loads.retain(|(i, _)| {
                    crate::sched_policy::lazy_pending_keep(*i, m, seed.sink_blocks, recent_lo)
                });
                // 硬断:回灌清单必须落在本 turn 的块表内（`s.block_table` 待会儿
                // 会被赋成 `chain[..m]`）—— 越界就是调度面口径分叉,不许带病往下。
                if let Some((i, _)) = pending_loads.iter().find(|(i, _)| *i >= m) {
                    return Err(ModelError::EngineInvariant {
                        what: format!(
                            "懒回灌:待回灌下标 {i} ≥ 复用面 {m}(表长) —— \
                                     命中面清单与复用面口径分叉"
                        ),
                    });
                }
                let holes = m
                    - pending_loads.len()
                    - chain[..m]
                        .iter()
                        .filter(|s| **s != PENDING_LOAD_PLACEHOLDER)
                        .count();
                owl_shared::log_info!(
                    "kvmem",
                    "懒回灌:复用面 {m} 块({} tok)= sink {} + recent {} tok \
                             ⇒ 回灌 {} 块(旧口径 {before})· 留洞 {holes} 块 \
                             (由视图选择 + reconcile 按需 stage-in)",
                    seed.cached_len,
                    seed.sink_blocks,
                    seed.recent_tokens,
                    pending_loads.len()
                );
                owl_shared::counter_inc!("kvmem.lazy_prefix.used");
                owl_shared::metrics::with_metrics_store(|m| {
                    m.counter_add("kvmem.lazy_prefix.holes", holes as u64, file!(), line!())
                });
            }
            None => {
                pending_loads.truncate(pending_loads.iter().take_while(|(i, _)| *i < m).count());
            }
        }
        let tail = hashes[m - 1];
        // 旧 target/MTP 表由 store 同屋摘除；旧 MTP 表随命中面重建
        //（保留前缀的 mtp 条目虽语义可复用，但 M2b 无 prefill extend，
        // 重建面 = 0 起步，草稿只影响速度）。
        self.memory
            .bank
            .commit_session_prefix(turn.session_id, m, &chain, &hashes, tail)?;
        // 纯 attention：KV 页边界自洽，不返回恢复键（否则 `cache_asset_missing`
        // 会把不存在的快照当资产缺失，整轮退回 fresh）。
        let restore_key = if state_free {
            None
        } else {
            Some(owl_store::SnapKey::at_boundary(tail))
        };
        Ok((m * page, restore_key, pending_loads, lazy))
    }

    /// **请求准入钩子调用**：engine 只收集 turn/请求事实，store 一次算完
    /// 保护面 + 准入 dry-run（不再由 engine 组装保护名单或直接调 core）。
    fn plan_admission_decision(
        &mut self,
        turn: u64,
        floor: owl_store::TurnFloor,
        ctx_tokens: usize,
        reserved_slots: usize,
        alloc_slots: usize,
    ) -> Result<owl_store::AdmissionDecision> {
        let (active, queued) = self.ingress.protect_turn_facts_for_store();
        let queued_prompt = self.ingress.queued_prompt_fact(turn);
        let req = owl_store::AdmissionRequest {
            turn,
            floor,
            ctx_tokens,
            reserved_slots,
            alloc_slots,
            page: self.device.page1(),
            prefix_cache: self.boot.cfg.knobs.prefix_cache,
            active: &active,
            queued: &queued,
            queued_prompt,
        };
        self.memory.bank.plan_admission_for_request(req)
    }

    /// **准入 plan 的生产路径**：plan →（EvictThen 时执行搬迁）→ 重新 plan
    /// → commit。返回 Committed/Queue/Reject，调度器只负责队列终局。
    ///
    /// 所有 store 状态变更都经 `plan_admission` / `commit_admission`；
    /// 这里不另算容量，也不持有事务对象。
    ///
    /// **入口唯一**（P0，2026-11-27）：地板/工作集校验、冷会话淘汰、
    /// 同会话零复用兜底、Queue 超时，都在本函数内一次判完；pump 循环头
    /// 不再跑第二套 `admission_gate`。
    async fn plan_admission_start(
        &mut self,
        turn: u64,
        mut floor: owl_store::TurnFloor,
        mut ctx_tokens: usize,
        mut reserved_slots: usize,
        mut alloc_slots: usize,
    ) -> Result<PlannedAdmission> {
        let Some(cached) = self
            .ingress
            .turns
            .queue
            .iter()
            .find(|t| t.id == turn)
            .map(|t| t.cached.min(t.prompt_ids.len()))
        else {
            return Ok(PlannedAdmission::Reject {
                code: "turn_cancelled",
                reason: "准入: 候选 turn 在 plan 前消失".into(),
            });
        };

        // **per-turn 工作集上限**（A7-bis）：耐受档的地板只能保工作集那么多
        // 页常驻；请求地板 > 工作集 = 承诺无法兑现 ⇒ 响亮拒（不静默夹）。
        let page = self.device.page1();
        let page_bytes = self.device.block_bytes().max(1);
        let ws_pages = self.boot.cfg.knobs.select_blocks.max(1);
        let req_pages = floor.floor_pages(ctx_tokens, page);
        if !floor.is_strict() && req_pages > ws_pages {
            // **工作集上限 = 装配期约束，不是请求拒绝理由**：容忍档地板
            // 超过工作集时压到工作集上限（可见内容变少，但请求继续）。
            // 真配置错由 boot 的 `check_dense_floor_gate` 负责。
            owl_shared::log_warn!(
                "admit",
                "per-turn 地板 {req_pages} 页 > 工作集 {ws_pages} 页 ⇒ 本次压到 {ws_pages} 页（不拒请求）"
            );
            floor = owl_store::TurnFloor::Pages(ws_pages);
        }

        // plan 读的是 Admission 快照（cache/session/floor），而 pump 的
        // `store_hook` 已经搬过块；进 plan 前先按账域账重算，避免用旧 cache
        // 把“已经腾够”误判成 EvictThen。
        self.memory.sync_pool_account(&self.ingress)?;
        let protect_session = self
            .ingress
            .queued_turn(turn)
            .map(|t| t.session_id)
            .unwrap_or(0);
        let mut facts = owl_store::AdmissionRecoveryFacts::default();
        let mut plan;
        loop {
            let decision =
                self.plan_admission_decision(turn, floor, ctx_tokens, reserved_slots, alloc_slots)?;
            let protect = decision.protect;
            plan = decision.plan;
            owl_shared::log_debug!(
                "kv-move",
                "admit-plan turn={turn} cached={cached} ctx={ctx_tokens} reserved={reserved_slots} alloc={alloc_slots} verdict={:?} protect_chains={} protect_snaps={}",
                plan.verdict,
                protect.chains.len(),
                protect.snaps.len()
            );
            facts.active_empty = self.ingress.active_is_empty();
            let stage = self
                .memory
                .bank
                .plan_admission_recovery_stage(&plan, facts);
            match stage {
                owl_store::AdmissionRecoveryStage::Done => break,
                owl_store::AdmissionRecoveryStage::EvictThen(need) => {
                    facts.evict_done = true;
                    let applied = self
                        .store_hook(crate::store_hook::StoreHook::capacity_scoped(
                            need,
                            protect.clone(),
                        ))
                        .await?;
                    let moved = applied.applied.offloaded
                        + applied.applied.dropped
                        + applied.applied.spilled
                        + applied.applied.onloaded
                        + applied.applied.snap_offloaded
                        + applied.applied.snap_dropped
                        + applied.applied.snap_spilled;
                    owl_shared::log_debug!(
                        "store",
                        "准入回收：store 判 EvictThen moved={moved}（out {} / drop {} / spill {} / in {}）",
                        applied.applied.offloaded,
                        applied.applied.dropped,
                        applied.applied.spilled,
                        applied.applied.onloaded
                    );
                    // 账变了，旧 plan 失效；同步 cache/floor 后再 dry-run。
                    self.memory.sync_pool_account(&self.ingress)?;
                }
                owl_store::AdmissionRecoveryStage::ColdReclaim => {
                    facts.cold_done = true;
                    let _ = self
                        .memory
                        .evict_cold_sessions_for_admission(
                            &mut self.device,
                            &self.ingress,
                            floor,
                            ctx_tokens,
                            reserved_slots,
                            protect_session,
                        )
                        .await?;
                }
                owl_store::AdmissionRecoveryStage::ForceRebuild => {
                    facts.rebuild_done = true;
                    let sid = protect_session;
                    if sid != 0 {
                        owl_shared::log_warn!(
                            "admit",
                            "turn {turn} 单请求准入不足 ⇒ 强制过期当前会话 {sid:#x} 后重 plan（不拒）"
                        );
                        self.memory
                            .force_rebuild_session(&mut self.device, &self.ingress, sid)
                            .await?;
                        self.memory.sync_pool_account(&self.ingress)?;
                        if let Some(ci) = self.ingress.turns.queue.iter().position(|t| t.id == turn)
                        {
                            self.refresh_queued_cached_hit(ci)?;
                            let l = admission_limits(&self.device, &self.boot);
                            if let Some(t) = self.ingress.queued(ci) {
                                let hf = facts_of_queued(t);
                                ctx_tokens = t
                                    .prompt_ids
                                    .len()
                                    .saturating_sub(t.resident_cached)
                                    .saturating_add(t.spec.max_new.min(2048))
                                    .saturating_add(self.device.dev.spec_rt.depth());
                                reserved_slots = hf.need_pages(&l).max(1);
                                alloc_slots = self
                                    .device
                                    .chain_alloc_slots(hf.prompt_tokens, hf.max_new)
                                    .max(reserved_slots)
                                    .max(1);
                            }
                        }
                    }
                }
                owl_store::AdmissionRecoveryStage::RejectHardware(reason) => {
                    return Ok(PlannedAdmission::Reject {
                        code: "hardware_capacity",
                        reason,
                    });
                }
            }
        }

        match plan.verdict.clone() {
            owl_store::AdmissionVerdict::Admit { .. } => {
                match self.memory.bank.commit_admission(
                    turn,
                    plan.floor_bytes(),
                    plan.reserved_slots,
                    plan.alloc_slots,
                ) {
                    Ok(applied) => {
                        // 准入通过 = 等待态结束；不要靠 `start_one` 的副作用清。
                        self.ingress.clear_admit_wait();
                        self.log_floor_grant(
                            turn,
                            floor,
                            ctx_tokens.saturating_add(cached),
                            cached,
                            page,
                            page_bytes,
                            applied.floor_bytes,
                        );
                        Ok(PlannedAdmission::Committed(applied))
                    }
                    // 资源耗尽/策略拒绝 = 本 turn 的准入终局；账本不变量/
                    // 预算错是引擎级错误，不能伪装成 429/no_memory。
                    Err(owl_store::StoreError::Exhausted(reason)) => Ok(PlannedAdmission::Reject {
                        code: "no_memory",
                        reason,
                    }),
                    Err(owl_store::StoreError::Reject(reason)) => Ok(PlannedAdmission::Reject {
                        code: "admission_policy",
                        reason,
                    }),
                    Err(e) => Err(ModelError::EngineInvariant {
                        what: format!("commit_admission: {e}"),
                    }),
                }
            }
            owl_store::AdmissionVerdict::Queue { reason } => {
                Ok(queue_admission(&mut self.ingress, &self.boot, turn, reason))
            }
            owl_store::AdmissionVerdict::Reject { reason } => Ok(PlannedAdmission::Reject {
                code: "no_memory",
                reason,
            }),
            // **EvictThen 必须和 Queue 一样受超时约束**。旧实现直接返回
            // Queue 文案、却不经过下面的等待计时 ⇒ store 每拍都判“搬完仍
            // EvictThen”时，turn 会无限留队（2026-11-28 183k 现场：客户端
            // 55s 断流，turn 仍未结算；日志 store.degrade 累计 6000+）。
            owl_store::AdmissionVerdict::EvictThen { .. } => Ok(queue_admission(
                &mut self.ingress,
                &self.boot,
                turn,
                "搬迁后仍为 EvictThen（账未变化）".into(),
            )),
        }
    }

    /// 调度决策(主机侧)：turn 启动判定(会话守卫/前缀匹配/快照
    /// 边界)+ 相位决策(prefill chunk / decode 步,host 派生量备齐)。
    /// 只动账(队列/会话账/块账房/活跃 turn)。
    ///
    /// **P0-4（2026-11-18）**：准入 = `plan_admission →（EvictThen 先执行）→
    /// commit_admission`；Grant 由 commit 一次发放，`start_one_planned` /
    /// `ensure_for_len` 只消费它。`StoreHook::Capacity` 只做保洁，不发 Grant。
    pub(crate) async fn schedule(&mut self) -> Result<SchedulerOutput> {
        let mut begin = None;
        // B5.1:多活跃 —— 有空位才允许起新 turn(其余逻辑不变)。
        // **准入排队中**(S3b §23.4 `Queue` 姿态):留队首不弹 —— 起 turn
        // 的权利在准入判决手里;弹了就会绕过判决直接撞 `ensure_for_len`。
        // ⚠ 段首既有“排队中 = Idle”在**多活跃**下必须收窄:已有活跃 turn
        // 时不许因队首被准入卡住而停泵(否则活跃会话被饿死)。
        // **P4 会话串行**：本拍可起跑的候选 = 队列里第一个"会话无活跃 turn"的
        // 排队项（同会话后继留队等前一个终了；不同会话按 FIFO）。
        let cand = self.ingress.startable_queue_idx();
        // **每拍都重新过准入**（2026-11-27 单入口）：`admit_wait` 只用于
        // 计时/超时，不是“跳过判决”的闸。旧 `admit_blocked` 在删除
        // `admission_gate` 后会让 Queue 的 turn 永远不再被重判。
        if self.ingress.active_len() < self.boot.cfg.knobs.max_batch.max(1) {
            // **准入（唯一放行口）**：槽位状态机 + store plan/commit。
            // · Admit  → plan_admission → commit_admission → 启动；
            // · Hold   → 队首**留原位**，本拍只推已有活跃（不许停摆）；
            // · Reject → 出队 + `Failed{admission:<code>}`（服务面翻 429）。
            let mut start_ok = true;
            let mut planned_start: Option<owl_store::AdmissionApplied> = None;
            if let Some(ci) = cand {
                self.refresh_queued_cached_hit(ci)?;
            }
            if let Some(head_facts) = cand
                .and_then(|ci| self.ingress.queued(ci))
                .map(facts_of_queued)
            {
                let l = admission_limits(&self.device, &self.boot);
                let s = self.memory.bank.store_facts()?;
                let running: Vec<crate::sched_policy::TurnFacts> = self
                    .ingress
                    .active_slice()
                    .iter()
                    .map(facts_of_active)
                    .collect();
                let now_ms = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_millis() as u64)
                    .unwrap_or(0);
                owl_shared::log_debug!(
                    "admit-dbg",
                    "head turn {} prompt={} 预算={} | free={} reserved={} usable={} run={} in_flight={}",
                    head_facts.turn,
                    head_facts.prompt_tokens,
                    head_facts.max_new,
                    s.free_pages,
                    s.reserved_pages,
                    s.usable_pages(l.reserve_pages),
                    running.len(),
                    s.in_flight_turns
                );
                match self.ingress.decide_slots(&l, &s, &head_facts, now_ms) {
                    crate::sched_policy::Verdict::Admit => {
                        owl_shared::metrics::with_metrics_store(|m| {
                            m.counter_add("admit.decision.admit", 1, file!(), line!())
                        });
                        // **Grant 必须在判决之后发**：否则它会进入本次判决的
                        // `StoreFacts.reserved_pages`，变成“自己占自己的位”。
                        // 分配面必须覆盖整条块表（超卖档的准入面只是工作集，
                        // 后续 prefill 仍会按 chunk 长表）；上界单源 =
                        // `chain_alloc_slots`（含 spec 轮 verify/propose 的滑越）。
                        let alloc_slots_full = self
                            .device
                            .chain_alloc_slots(head_facts.prompt_tokens, head_facts.max_new)
                            .max(1);
                        let (floor, ctx_tokens) = {
                            let t =
                                cand.and_then(|ci| self.ingress.queued(ci)).ok_or_else(|| {
                                    ModelError::EngineInvariant {
                                        what: "准入: 候选 turn 在 plan 前消失".into(),
                                    }
                                })?;
                            let floor = t
                                .opts
                                .dense_floor
                                .unwrap_or(self.boot.cfg.knobs.dense_floor);
                            // **首 token 前的地板只按小段生成余量算**：
                            // `max_new=32768` 全额进地板会把 160k 前缀整链
                            // 下沉 host，下一轮再整链回灌（实测 2.7GB /
                            // +4–8s TTFT）。完整预算仍由 `reserved_slots`
                            // 单独校验；这里只定“起跑前必须驻留”的下限。
                            let ctx = t
                                .prompt_ids
                                .len()
                                .saturating_sub(t.resident_cached)
                                .saturating_add(t.spec.max_new.min(2048))
                                .saturating_add(self.device.dev.spec_rt.depth());
                            (floor, ctx)
                        };

                        // **本 turn 真实新增驻留 = 未驻留 prompt + 32K 生成预算**：
                        // `need_pages` 已经扣掉 cached 前缀，不能再扣一次，也不能
                        // 只留 2K 地板——否则 32K 生成空间没进准入账，后面
                        // `ensure_for_len` 会在起跑后撞槽池。
                        let reserved_slots = head_facts.need_pages(&l).max(1);
                        let alloc_slots = alloc_slots_full.max(reserved_slots);
                        // **Plan/DryRun**：先用 store 账本算一份“现在放行”的计划。
                        // 只有 plan 明确 Admit 才走 commit；其余姿态保留旧路径，
                        // 等 EvictThen 的搬迁/排队语义单独切。
                        match self
                            .plan_admission_start(
                                head_facts.turn,
                                floor,
                                ctx_tokens,
                                reserved_slots,
                                alloc_slots,
                            )
                            .await?
                        {
                            PlannedAdmission::Committed(applied) => {
                                owl_shared::metrics::with_metrics_store(|m| {
                                    m.counter_add("admit.plan.commit", 1, file!(), line!())
                                });
                                planned_start = Some(applied);
                            }
                            PlannedAdmission::Queue(reason) => {
                                start_ok = false;
                                owl_shared::metrics::with_metrics_store(|m| {
                                    m.counter_add("admit.plan.queue", 1, file!(), line!())
                                });
                                if self.ingress.admit_wait().is_none() {
                                    self.ingress.set_admit_wait(head_facts.turn);
                                }
                                owl_shared::log_info!(
                                    "admit",
                                    "准入排队 turn {}（会话 {:#x}）：{reason}",
                                    head_facts.turn,
                                    head_facts.session
                                );
                            }
                            PlannedAdmission::Reject { code, reason } => {
                                start_ok = false;
                                owl_shared::metrics::with_metrics_store(|m| {
                                    m.counter_add("admit.plan.reject", 1, file!(), line!())
                                });
                                self.ingress.note_rejected(
                                    head_facts.session,
                                    now_ms,
                                    crate::sched_policy::Reason::NoMemory {
                                        need_pages: reserved_slots,
                                        free_pages: s.usable_pages(l.reserve_pages),
                                    },
                                );
                                self.ingress.note_reject(head_facts.session, code);
                                let eta =
                                    self.ingress.eta_ms(l.max_batch, self.ingress.queue_len());
                                // F-18 统一收口：出队 + 临时会话清理 + Failed +
                                // `store.admit.reject` 指标 + sync 都在这一处。
                                self.reject_queued_turn(head_facts.turn, code, reason, Some(eta))?;
                            }
                        }
                    }
                    crate::sched_policy::Verdict::Hold => {
                        start_ok = false;
                        owl_shared::metrics::with_metrics_store(|m| {
                            m.counter_add("admit.decision.hold", 1, file!(), line!())
                        });
                    }
                    crate::sched_policy::Verdict::Reject { reason, .. } => {
                        owl_shared::metrics::with_metrics_store(|m| {
                            m.counter_add(
                                &format!("admit.decision.reject.{}", reason.code()),
                                1,
                                file!(),
                                line!(),
                            )
                        });
                        start_ok = false;
                        let t = match cand {
                            Some(ci) if ci < self.ingress.queue_len() => {
                                self.ingress.take_queued(ci)
                            }
                            _ => None,
                        }
                        .ok_or_else(|| ModelError::EngineInvariant {
                            what: "admission: 刚判过的候选消失".into(),
                        })?;
                        // **F-18**: 排队终局统一收口（准入账/等待槽）。
                        self.memory.drop_queued_turn(&mut self.ingress, &t);
                        self.ingress
                            .note_rejected(head_facts.session, now_ms, reason);
                        self.ingress
                            .turns
                            .note_reject(head_facts.session, reason.code());
                        // 按**真实队列 + EWMA** 估退避（P3-c）
                        let eta = self
                            .ingress
                            .turns
                            .eta_ms(l.max_batch, self.ingress.queue_len());
                        owl_shared::log_warn!(
                            "admit",
                            "准入拒绝 turn {}（会话 {:#x}）：{}",
                            t.id,
                            head_facts.session,
                            reason.code()
                        );
                        self.ingress.push_event(crate::turn::TurnEvent::Failed {
                            turn: t.id,
                            err: crate::turn::TurnError::rejected(
                                crate::turn::AdmissionReject::new(reason.code(), Some(eta), ""),
                            ),
                        });
                    }
                }
            }
            if start_ok {
                // 起跑的就是本拍选中的候选（不是盲目 `pop_front` —— 队首可能
                // 被同会话串行挡住，弹错对象 = 结构互踩）。P4
                let picked = match cand {
                    Some(ci) if ci < self.ingress.queue_len() => self.ingress.take_queued(ci),
                    _ => None,
                };
                if let Some(turn) = picked {
                    let facts = facts_of_queued(&turn);
                    let turn_id = turn.id;
                    let applied =
                        planned_start
                            .take()
                            .ok_or_else(|| ModelError::EngineInvariant {
                                what: "准入放行但无 plan 提交结果（store 账未落）".into(),
                            })?;
                    let start_result = self.start_one_planned(turn, applied).await;
                    match start_result {
                        Ok(b) => {
                            begin = Some(b);
                            self.ingress.note_started(&facts);
                        }
                        Err(e) => {
                            // **turn 级失败，不是引擎级失败**（2026-11-08 真机 P0）。
                            // 启动失败的 turn 从没进过 `active`，而 `abandon` 只能
                            // 从 `executing`/活跃首猜归属 ⇒ 返回 `Err` 会：① 把别家
                            // 活跃 turn 连坐弃掉并给它发 500；② 失败请求的 sink 收
                            // 不到终态（HTTP 永挂）。
                            // 与 `reject_queued_turn` 同一口径：坏一个 turn，就只给
                            // 它一个 `Failed`，泵继续跑（`Idle`/下一步都会排空队列）。
                            // **单一围栏**：Grant + admission + GDN 行一次收口
                            // （plan/commit 路径可能已登记，不能只退 Grant）。
                            if let Err(rb) = self.memory.bank.finish_turn(turn_id) {
                                owl_shared::log_warn!(
                                    "sched",
                                    "turn {turn_id} 启动失败收尾失败：{rb}（原错误：{e}）"
                                );
                            }
                            owl_shared::log_warn!(
                                "sched",
                                "turn {turn_id} 启动失败（只弃本 turn）：{e}"
                            );
                            // 错误不再上抛 ⇒  executor 的 `PoolExhausted ⇒
                            // relieve_pressure` 也得在这里补上，否则池一直紧着，
                            // 下一个长请求还会以同一形状失败。
                            if matches!(e, ModelError::PoolExhausted { .. }) {
                                match self.relieve_pressure().await {
                                    Ok((freed, k, hkv, hsnap)) => owl_shared::log_warn!(
                                        "store",
                                        "显存压力:已收缩(缓存回收 {:.1}MiB + 目标腾 {k} KV 槽 + {hkv} KV 宿主块 + {hsnap} 快照)⇒ 泵继续",
                                        freed as f64 / 1048576.0
                                    ),
                                    Err(pe) => owl_shared::log_warn!(
                                        "store",
                                        "收缩失败（继续跑,下次再试）: {pe}"
                                    ),
                                }
                            }
                            self.ingress.push_event(crate::turn::TurnEvent::Failed {
                                turn: turn_id,
                                err: e.to_string().into(),
                            });
                        }
                    }
                } else if let Some(applied) = planned_start.take() {
                    // 队首在判决后消失（理论竞态）⇒ 已提交的账必须归还。
                    if let Err(e) = self.memory.bank.finish_turn(applied.grant.turn) {
                        owl_shared::log_warn!(
                            "sched",
                            "准入竞态收尾失败 turn {}: {e}",
                            applied.grant.turn
                        );
                    }
                }
            }
        }
        // 队列空 + 无活跃 ⇒ Idle(有活跃则继续本步相位决策)
        if self.ingress.active_is_empty() {
            return Ok(SchedulerOutput::Idle);
        }

        // ── 批 decode 门（**只注入事实**；决策在 `PhaseSched` P3） ─────────
        // 判据(全部成立才把 `batch_ok` 置真;任一不成立 = 本拍单 turn 路):
        // ① 至少 2 个活跃且都在生成相位(无 prefill 欠账);
        // ② **无投机**(depth==0):spec 轮的 GDN 是顺序块 + 快照,批化是 M2;
        // ③ 单 rank(TP 的 AR 批语义未审,R8);④ 选择层视图关闭(页表需 per-row)。
        // **TP2 真批**：批图在两 rank 各捕获一份；执行器同时推进两图
        // （图内含 AR）。缺 peer 图 = 调度门失守 ⇒ 本拍退回单 turn 路。
        let tp_batch_ready = match self.device.peer.as_mut() {
            None => true,
            Some(p) => self.device.dev.graphs.batch.is_some() && p.graphs.batch.is_some(),
        };
        let batch_ok = self.boot.cfg.knobs.max_batch > 1
            && self.ingress.active_len() >= 2
            && self.ingress.active_slice().iter().all(|a| {
                // 只要 prefill 已喂完，decode 行只吃 KV/GDN；VLM 的
                // embd/replay 面只在 prefill 用，图像轮进入 gen 后同样可批。
                a.fed >= a.prompt_ids.len()
            })
            && tp_batch_ready
            && !self.telemetry.sel.has_view();

        // ── 相位决策（**单一口径**：策略全在 `PhaseSched`，引擎只喂事实） ──
        // 旧的两套实现（`slice_every>0` 走状态机 / =0 走内联判据）已删：
        // 同一件事两套判据就是两个会漂移的答案（2026-11-16 用户裁决 B）。
        let facts: Vec<crate::sched_policy::TurnFacts> = self
            .ingress
            .turns
            .active
            .iter()
            .map(|a| {
                let fed = a.fed.min(a.prompt_ids.len());
                let phase = if fed < a.prompt_ids.len() {
                    crate::sched_policy::PhaseSz::Prefill
                } else {
                    crate::sched_policy::PhaseSz::Gen
                };
                crate::sched_policy::TurnFacts {
                    turn: a.id,
                    session: a.session_id,
                    prompt_tokens: a.prompt_ids.len(),
                    cached_tokens: a.cached_start.min(a.prompt_ids.len()),
                    max_new: a.reserve_new,
                    fed,
                    out_len: a.out.len(),
                    phase,
                    spec: self.device.dev.spec_rt.depth() > 0,
                }
            })
            .collect();
        let mut plan = self
            .ingress
            .turns
            .phase
            .next(&facts, batch_ok, std::time::Instant::now())
            .ok_or_else(|| ModelError::EngineInvariant {
                what: "相位计划为空（活跃席位却在册）".into(),
            })?;

        // ── **多路 spec verify 合批**（M2；先于单 turn spec 分派）──
        //
        // 判据：该子集都在 gen、都未降级、同一 active depth；批 verify 图在
        // 两 rank 都捕获、且**该宽**的图在场；无选择层视图。满足后本拍只做一次
        // target verify，随后逐 turn accept/fold。
        // **词表切档（`tp_vocab_split`）已解**（2026-11-27）：批图自带
        // `tokv`/`cand` 槽，收割面在 host 逐行拼接两 rank 半表
        // （`stage_batch_all`）⇒ 不再排除切档。
        let tp_spec_batch_ready = match self.device.peer.as_mut() {
            None => true,
            Some(p) => p.graphs.has_spec_batch(),
        };
        let mut spec_depths: Vec<usize> = Vec::with_capacity(self.ingress.active_len());
        for a in self.ingress.active_slice() {
            let d = if self.device.dev.spec_rt.adaptive() && a.spec.adaptive_downshift {
                self.device.dev.spec_rt.depth_min()
            } else {
                self.device.dev.spec_rt.depth_for_pos(a.fed)
            };
            spec_depths.push(d);
        }
        let page = self.device.page1();
        // **多路 spec 合批**（M2；2026-11-27 从写死 2 路推广到 N 路，并改成
        // **逐 turn 就绪**）：旧门是"整组就绪"——任一 active turn 在 prefill /
        // 降级 / 深度不符 / 有宿主洞 ⇒ **一拍都不批**，4 路里一漂移就全掉回
        // solo（实测混合 workload 的 4 路聚合因此只剩 ~197 t/s）。现在按
        // 「本拍可批的子集」取：宽度 = min(就绪数, max_batch) 的**最大已捕宽**。
        // 为什么只能挑已捕宽：批图按宽度定形（行数/记录槽/scratch），跨宽借图
        // = 行布局错位（M2 的 P0 家族）⇒ 绝不跨宽。
        let prod_depth = self.device.dev.spec_rt.depth();
        let mut ready: Vec<BatchReady> = Vec::new();
        if self.device.dev.spec_rt.batch_spec_enabled()
            && !self.device.dev.spec_rt.batch_verify_disabled()
            && self.boot.cfg.knobs.max_batch >= 2
            && prod_depth > 0
            // M2 批路径只服务 DFlash2：MTP 的 propose 族按 depth 绑 hid（批内
            // 逐 turn 不同）⇒ MTP 走单 turn 兜底（不静默批错）。
            && self.device.dev.spec_rt.mode() == crate::spec_runtime::SpecMode::DFlash2
            && tp_spec_batch_ready
            && !self.telemetry.sel.has_view()
            // **begin 与批同拍互斥**（2026-11-27）：`execute_begin` 是单 turn
            // 调用点（要 `turns.active()` 选中），而批动作 `select(None)`。
            // 旧实现只在 ready≥2 时批，那时槽位已满、不可能同拍起新 turn；
            // W=1 统一后必须显式互斥 —— 起 turn 的这一拍先走单 turn 路，
            // 下一拍再批（代价 1 步）。
            && begin.is_none()
        {
            for (i, a) in self.ingress.active_slice().iter().enumerate() {
                if a.fed < a.prompt_ids.len()
                    || a.spec.adaptive_downshift
                    || spec_depths[i] != prod_depth
                {
                    continue;
                }
                let need = (a.fed + prod_depth + 1).div_ceil(page).max(1);
                let no_hole = self.memory.session(a.session_id).is_ok_and(|s| {
                    !s.block_table
                        .iter()
                        .take(need)
                        .any(|b| *b == PENDING_LOAD_PLACEHOLDER)
                });
                if no_hole {
                    ready.push(BatchReady {
                        idx: i,
                        fed: a.fed,
                        turn: a.id,
                    });
                }
            }
            // **最少推进优先**：无状态轮转 ⇒ 落后的一路先被批；批完它前进后
            // 自然轮到别人，不会把某几路饿死。
            ready.sort_by_key(|r| (r.fed, r.turn));
        }
        if prod_depth > 0
            && matches!(
                plan.kind,
                crate::sched_policy::Kind::Decode | crate::sched_policy::Kind::BatchDecode
            )
        {
            // **W=1 也走批路径**（统一执行模型）：只要有 1 个就绪 turn 且 W=1
            // 图在场，就用 BatchSpec；solo 收割只留给降级/洞/深度不符的兜底。
            let width = if !ready.is_empty() {
                self.device
                    .dev
                    .graphs
                    .spec_batch_widths()
                    .filter(|&w| w <= ready.len() && w <= self.boot.cfg.knobs.max_batch)
                    .max()
            } else {
                None
            };
            if let Some(n) = width {
                // 选定后**按 active 序**排回去：批内行组序是 fold/propose/记录的
                // 位置基准（`turn_idx·rows_per`），"谁先谁后"只应当在**挑选**时
                // 生效；全就绪档因此与旧实现逐位同序（2 路零行为变化）。
                let mut picked: Vec<usize> = ready.iter().take(n).map(|r| r.idx).collect();
                picked.sort_unstable();
                let mut rows = Vec::with_capacity(n);
                for i in picked {
                    rows.push(self.spec_row_of(i, prod_depth)?);
                }
                self.ingress.select(None);
                return Ok(SchedulerOutput::Step {
                    begin,
                    action: StepAction::BatchSpec { rows },
                });
            }
        }

        // P3 批：全 gen ⇒ 批。S4：**一个决策点** —— spec（depth>0）优先，
        // 裸 decode（depth==0）其次；spec 不就绪则回退单 turn（策略轮转律）。
        if matches!(plan.kind, crate::sched_policy::Kind::BatchDecode) {
            if prod_depth == 0 {
                let n = self
                    .ingress
                    .turns
                    .active
                    .len()
                    .min(self.boot.cfg.knobs.max_batch);
                let mut rows = Vec::with_capacity(n);
                for i in 0..n {
                    rows.push(self.decode_row_of(i)?);
                }
                self.ingress.select(None);
                return Ok(SchedulerOutput::Step {
                    begin,
                    action: StepAction::BatchDecode { rows },
                });
            }
            // spec 就绪集为空（洞/降级/深度不符/begin 同拍）⇒ 单 turn 回退。
            let Some(tid) = self.ingress.pick_decode_turn(&facts) else {
                return Err(ModelError::EngineInvariant {
                    what: "全 gen 批步无就绪 turn 且无单 turn 可回退".into(),
                });
            };
            plan.kind = crate::sched_policy::Kind::Decode;
            plan.turn = tid;
        }

        let pick_idx = self
            .ingress
            .turns
            .active
            .iter()
            .position(|a| a.id == plan.turn)
            .ok_or_else(|| ModelError::EngineInvariant {
                what: format!("phase 计划指向不存在的 turn {}", plan.turn),
            })?;
        let pick_id =
            self.ingress
                .active_id(pick_idx)
                .ok_or_else(|| ModelError::EngineInvariant {
                    what: "decode pick 越界".into(),
                })?;
        self.ingress.select(Some(pick_id));

        let act = self.ingress.active_turn()?;
        // 计划与事实必须一致（显式：漂移就响亮拒，不静默走错相位）。
        let wants_prefill = matches!(plan.kind, crate::sched_policy::Kind::Prefill);
        if wants_prefill != (act.fed < act.prompt_ids.len()) {
            return Err(ModelError::EngineInvariant {
                what: format!(
                    "相位计划 {:?} 与 turn {} 事实不一致（fed {}/{}）",
                    plan.kind,
                    act.id,
                    act.fed,
                    act.prompt_ids.len()
                ),
            });
        }
        if wants_prefill {
            let base = act.fed;
            let remaining = act.prompt_ids.len() - base;
            // 块长:配置块长 ∩ 剩余(E1 paged 核后无 256 窗钳制;
            // 全局注意力语义,长 ctx 安全)
            //
            // **C2（2026-11-28）**：有 gen 在跑时把块长压到
            // `PREFILL_SLICE_TOKENS`，给在位 decode 一个 ITL 上界；没有 gen
            // 时用满 `prefill_chunk`（TTFT 优先）。判据与 `PhaseSched::next`
            // 的 `gen` 同源：active 中有人已 `fed >= prompt_len`。
            let page = self.device.page();
            let has_gen = self
                .ingress
                .turns
                .active
                .iter()
                .any(|a| a.fed >= a.prompt_ids.len());
            let chunk_cap = crate::sched_policy::prefill_cap(self.boot.cfg.prefill_chunk, has_gen);
            let mut chunk = prefill_step_chunk_msg(
                base,
                act.prompt_ids.len(),
                chunk_cap,
                prefill_tail_merge_for(chunk_cap),
                prefill_align_page(self.boot.cfg.knobs.prefix_cache, page),
                &act.msg_snaps,
                &act.evict_snaps,
                crate::engine::SNAP_MSG_MIN_SPAN,
            )
            .unwrap_or_else(|| remaining.max(1));
            // **图像结束点优先成块**（2026-11-26）：默认只把 prompt 尾页对齐，
            // 会让“图尾 + 用户问题”的尾巴把图尾 32/64 tok 切进下一轮重算，
            // 下一轮 VLM 不得不重新 merge 上一张图。若本步内有一张图的
            // padded end 落在页边界，提前切到图尾，让整张图进前缀缓存。
            // 不增加块数（只是把尾块变短），也不改任何分辨率。
            if page > 0 {
                // 允许**向前扩一页**把图尾包进本块（默认页对齐只会切到
                // prompt 尾的上一页，图尾常比它多 32 tok；只“缩短”会在
                // 下一拍多出一个 32-token 块，反而更慢）。
                let extend_cap = (base + chunk + page).min(base + remaining);
                if let Some(end) = act
                    .img_spans
                    .iter()
                    .map(|sp| sp.end)
                    .filter(|&e| e > base && e <= extend_cap && e % page == 0)
                    .min()
                {
                    chunk = end - base;
                }
            }
            // 片长 = 上面算出的**正常一步**（片长不再有第二处读取：相位只决定
            // 谁跑/何时插片，chunk 几何归引擎）。
            let action = StepAction::Prefill {
                chunk_ids: act.prompt_ids[base..base + chunk].to_vec(),
                base,
                is_last: base + chunk >= act.prompt_ids.len(),
            };
            return Ok(SchedulerOutput::Step { begin, action });
        }

        // 生成相位:decode 单步 / 投机轮(host 派生量备齐 —— 物理槽/跨页增长)
        let (sid, token, pos) = {
            let act = self.ingress.active_turn()?;
            (
                act.session_id,
                *act.out.last().ok_or_else(|| ModelError::EngineInvariant {
                    what: "生成相位但 out 为空(相位判定漂移)".into(),
                })?,
                act.fed,
            )
        };
        // 自适应 depth：降到浅档时只跑 depth_min；其余按位置档位。
        let active_depth = if self.device.dev.spec_rt.adaptive()
            && self.ingress.active_turn()?.spec.adaptive_downshift
        {
            self.device.dev.spec_rt.depth_min()
        } else {
            self.device.dev.spec_rt.depth_for_pos(pos)
        };
        // **target live 宽度 = P+1**（NInfer 同律）：proposal 仍算满 W=K+1，
        // target 图也仍是 T=K+1（owl 图定形），但 P< K 时只提交前 P+1 行。
        // rem=1 时直接裸 decode；P 的截断在 `execute_spec_round` 内做
        // （那里有 `max_new - out.len()` 与 fold/发射账）。
        let remaining_out = {
            let act = self.ingress.active_turn()?;
            act.max_new.saturating_sub(act.out.len())
        };
        // leave-gap 的 target verify/replay 已用 `next_rope_pos` 的 rope_delta；
        // 草稿仍走既有 token 位置（只影响 AL，不影响 greedy 恒等）。
        let spec = if self.device.dev.spec_rt.depth() == 0 || remaining_out <= 1 {
            0
        } else {
            active_depth
        };
        // **本步执行者的行号**（F-16）：必须取 `turns.active()`（`executing` 选中
        // 的 turn），不能取 `active.first()` —— 合批档 + spec 时多活跃，轮转选中
        // 的可能是 #2；取错 = 用别家会话的 GDN 行做 verify/decode。
        let gdn_row = self.ingress.active_turn()?.gdn_slot;
        let grant = self.ingress.active_turn()?.grant;
        let (kv_slot, kv_slots, gdn_slot, grew) = {
            let need = pos + spec + 1;
            let before = self.memory.session(sid)?.block_table.len();
            // **P0-4**：消费本 turn 的准入 Grant。
            let len = self.memory.ensure_for_len(sid, grant, need)?;
            let grew = len != before;
            let page = self.device.page();
            let s = self.memory.session(sid)?;
            let slot_at = |p: usize| {
                let b = s.block_table[p / page];
                b * page as u32 + (p % page) as u32
            };
            if spec > 0 {
                // 槽表 = verify 块位(pos..pos+spec);余槽补 0(消费面
                // 自算物理槽,此表仅 decode 回退臂消费 depth+1 个)
                let mut kv_slots = [0u32; owl_shared::config::SPEC_VERIFY_ROWS_MAX + 1];
                for (i, sl) in kv_slots.iter_mut().enumerate() {
                    if i <= spec {
                        *sl = slot_at(pos + i);
                    }
                }
                (slot_at(pos), Some(kv_slots), gdn_row, grew)
            } else {
                (slot_at(pos), None, gdn_row, grew)
            }
        };
        match kv_slots {
            Some(kv_slots) => Ok(SchedulerOutput::Step {
                begin,
                action: StepAction::SpecRound {
                    token,
                    pos,
                    kv_slots,
                    gdn_slot,
                    grew,
                    depth: spec,
                },
            }),
            None => Ok(SchedulerOutput::Step {
                begin,
                action: StepAction::Decode {
                    token,
                    pos,
                    kv_slot,
                    gdn_slot,
                    grew,
                },
            }),
        }
    }
}

#[cfg(test)]
mod prefill_tail_merge_tests {
    use super::*;

    #[test]
    fn start_need_counts_pending_restore_slots() {
        // 43,744 tok / 32 = 1367 页；块表全是占位符 ⇒ 必须腾 1367 槽回灌。
        assert_eq!(super::start_slots_needed(32 * 1367, 1367, 1367, 32), 1367);
        // 目标 30 页：表头 3 槽已有、另 3 页待回灌、尾再长 27 页 ⇒ 共需 30 槽。
        assert_eq!(super::start_slots_needed(96 * 10, 3, 3, 32), 30);
        // 无占位符时退化为旧语义。
        assert_eq!(super::start_slots_needed(96, 1, 0, 32), 2);
    }

    /// 纯函数面:本模块的测试不需要设备/引擎实例,只需一个具体的 `D` 占位
    /// (`prefill_step_chunk` 不使用 `D`;用 `owl_cpu::CpuFace` 作哑元)。
    /// 1024 档启用 128 合并；2048 档仍 0（不越 20G 激活预算）。
    #[test]
    fn tail_merge_gate_is_chunk_sized() {
        assert_eq!(super::prefill_tail_merge_for(1024), 128);
        assert_eq!(super::prefill_tail_merge_for(512), 128);
        assert_eq!(super::prefill_tail_merge_for(2048), 0);
    }

    /// tail_merge = 0 ⇒ 旧行为(min(cfg, 剩余),永不合并)。
    #[test]
    fn tail_merge_off_is_old_behavior() {
        // (page = 0 = 关页对齐 ⇒ 纯 L4 语义;与旧断言逐字相同)
        assert_eq!(prefill_step_chunk(0, 2048, 512, 0, 0), Some(512));
        assert_eq!(prefill_step_chunk(2048 - 4, 2048, 512, 0, 0), Some(4));
        assert_eq!(prefill_step_chunk(0, 100, 512, 0, 0), Some(100));
        assert_eq!(prefill_step_chunk(100, 100, 512, 0, 0), None);
    }

    /// tail_merge = 512 ⇒ 剩余 ≤ 1024 一口气吃完(尾块合并;最大块 1024)。
    #[test]
    fn tail_merge_merges_small_tail() {
        // 516 ⇒ 单块(消灭 512+4 的两块结构)
        assert_eq!(prefill_step_chunk(0, 516, 512, 512, 0), Some(516));
        // 8244:前段仍 512,最后一段 564(合并 512+52)
        assert_eq!(prefill_step_chunk(0, 8244, 512, 512, 0), Some(512));
        assert_eq!(prefill_step_chunk(7680, 8244, 512, 512, 0), Some(564));
        // 1024 恰在界上 ⇒ 吃完;1025 ⇒ 回 512
        assert_eq!(prefill_step_chunk(0, 1024, 512, 512, 0), Some(1024));
        assert_eq!(prefill_step_chunk(0, 1025, 512, 512, 0), Some(512));
        // 1 token 也推得动
        assert_eq!(prefill_step_chunk(0, 1, 512, 512, 0), Some(1));
    }

    /// **页对齐**(page = 32;前缀复用闭环):末段切到最后一个整页边界；
    /// 已有前缀的 ≤4 页追加例外（2026-11-26 有界小尾巴），避免 42 tok
    /// append 被切成 32+10 两块。
    #[test]
    fn page_align_runs_for_tail_except_bounded_small_append() {
        // 单块 + 尾端不对齐 ⇒ 切在最后一个整页边界(64 + 19)
        assert_eq!(prefill_step_chunk(0, 83, 512, 512, 32), Some(64));
        // 已有前缀、增量 ≤4 页 ⇒ 不再切（2026-11-26 有界小尾巴）
        assert_eq!(prefill_step_chunk(64, 83, 512, 512, 32), Some(19));
        // 187 tok(探针 T2 形状)⇒ 160 + 27
        assert_eq!(prefill_step_chunk(0, 187, 512, 512, 32), Some(160));
        // 尾端**恰好对齐** ⇒ 不动(已有边界)
        assert_eq!(prefill_step_chunk(0, 128, 512, 512, 32), Some(128));
        // agent 追问 42 tok：旧行为切 32+10（两块固定税）⇒ 新行为一块吃完。
        assert_eq!(prefill_step_chunk(3168, 3210, 1024, 0, 32), Some(42));
        // 增量 ≤4 页仍一块；超过 4 页恢复“每请求页对齐快照”。
        assert_eq!(prefill_step_chunk(3200, 3264, 1024, 0, 32), Some(64));
        assert_eq!(prefill_step_chunk(3200, 3328, 1024, 0, 32), Some(128));
        assert_eq!(prefill_step_chunk(3200, 3330, 1024, 0, 32), Some(128));
        // 短于一页 ⇒ 切了也没边界可落 ⇒ 不动
        assert_eq!(prefill_step_chunk(0, 20, 512, 512, 32), Some(20));
        // **中途段**仍按配置(不是最后一段 ⇒ 不动)
        assert_eq!(prefill_step_chunk(512, 8244, 512, 512, 32), Some(512));
        // **小尾块也必须切**（569→544+20；27B 追问缓存回归的硬门）：
        // fed=3488 页对齐、剩余 203 也必须切到 3680，下一轮才有快照可用。
        assert_eq!(prefill_step_chunk(3488, 3691, 2048, 0, 32), Some(192));
        assert_eq!(prefill_step_chunk(3680, 3691, 2048, 0, 32), Some(11));
        assert_eq!(prefill_step_chunk(7680, 8244, 512, 1024, 32), Some(544));
        assert_eq!(prefill_step_chunk(8224, 8244, 512, 1024, 32), Some(20));
        // tail_merge=0 ⇒ 前段 512；尾段 52 是“已有前缀 + ≤4 页增量”，
        // 不再切出 20 tok 的固定税残块；超过 4 页仍每请求落快照。
        assert_eq!(prefill_step_chunk(7680, 8244, 512, 0, 32), Some(512));
        assert_eq!(prefill_step_chunk(8192, 8244, 512, 0, 32), Some(52));
        // 关对齐(page = 0)= 纯 L4
        assert_eq!(prefill_step_chunk(0, 83, 512, 512, 0), Some(83));
        // 尾块 > 1024 ⇒ 同样对齐
        assert_eq!(prefill_step_chunk(1024, 2100, 2048, 0, 32), Some(1056));
    }

    /// 消息边界切块:只在正常 step 内部提前切;点等于 end/太近/已过都不切。
    #[test]
    fn msg_boundary_cuts_inside_normal_step() {
        let page = 32;
        // 9728 + 512 = 10240;边界 9920 在中间 ⇒ 切到 9920(192 tok)。
        assert_eq!(
            prefill_step_chunk_msg(9728, 12000, 512, 0, page, &[9920], &[], 0),
            Some(192)
        );
        // 距 fed 192 < min_span 256 ⇒ 不切,保留正常 512。
        assert_eq!(
            prefill_step_chunk_msg(9728, 12000, 512, 0, page, &[9920], &[], 256),
            Some(512)
        );
        // 点在 normal step 之外(== end)⇒ 不额外切。
        assert_eq!(
            prefill_step_chunk_msg(9728, 12000, 512, 0, page, &[10240], &[], 0),
            Some(512)
        );
        // 点已经 <= fed ⇒ 忽略；点恰等于 fed 也必须忽略（step=0 会炸算子）。
        assert_eq!(
            prefill_step_chunk_msg(9728, 12000, 512, 0, page, &[9696], &[], 0),
            Some(512)
        );
        assert_eq!(
            prefill_step_chunk_msg(9728, 12000, 512, 0, page, &[9728], &[], 0),
            Some(512)
        );
        // 多个点:取第一个 >= fed+min_span 的。
        assert_eq!(
            prefill_step_chunk_msg(9728, 12000, 512, 0, page, &[9792, 9920], &[], 128),
            Some(192)
        );
        // 小尾块(564 ≤ 1024)不按**消息边界**切；但**页对齐**仍切一刀
        // （2026-11-15：每请求落快照）⇒ 544 + 20，不切 8192。
        assert_eq!(
            prefill_step_chunk_msg(7680, 8244, 512, 1024, page, &[8192], &[], 0),
            Some(544)
        );
        // 尾块 > 1024 时仍按消息边界切（大段尾块的快照收益值得多一块）。
        assert_eq!(
            prefill_step_chunk_msg(1024, 2400, 512, 1024, page, &[2200], &[], 0),
            Some(1176)
        );
        // 空点集 = 旧行为。
        assert_eq!(
            prefill_step_chunk_msg(9728, 12000, 512, 0, page, &[], &[], 0),
            Some(512)
        );
    }

    /// **硬快照点（可删图锚点）**：不受 `min_span` 节流、小尾块也切 ——
    /// 它是删除发生时“图前前缀”唯一的 GDN 恢复面（2026-11-13）。
    #[test]
    fn hard_snap_points_always_cut() {
        let page = 32;
        // 正常步长内部：切到锚点。
        assert_eq!(
            prefill_step_chunk_msg(0, 300, 1024, 0, page, &[], &[192], 0),
            Some(192)
        );
        // `min_span` 再大也不节流硬点（与 msg_snaps 的差异）。
        assert_eq!(
            prefill_step_chunk_msg(0, 300, 1024, 0, page, &[], &[64], 4096),
            Some(64)
        );
        // 页对齐的尾巴里也切：prompt 320 已页对齐、锚点 288 在其内部。
        assert_eq!(
            prefill_step_chunk_msg(0, 320, 1024, 0, page, &[], &[288], 0),
            Some(288)
        );
        // 硬点与消息点同时在场：硬点优先（它是删除面的唯一恢复点）。
        assert_eq!(
            prefill_step_chunk_msg(9728, 12000, 512, 0, page, &[9920], &[9792], 0),
            Some(64)
        );
        // 已过 / 等于 fed / 超出 step 的硬点都忽略（不产生 step=0）。
        assert_eq!(
            prefill_step_chunk_msg(9728, 12000, 512, 0, page, &[], &[9728], 0),
            Some(512)
        );
        assert_eq!(
            prefill_step_chunk_msg(9728, 12000, 512, 0, page, &[], &[9600], 0),
            Some(512)
        );
    }

    /// **生成相位页边界快照的一轮判定**(`decode_boundary_in`)——
    /// 本轮提交 `(pos, fed_new]` 跨过哪张边界、步长何时把它节掉。
    #[test]
    fn decode_boundary_is_largest_crossed_page() {
        let page = 32;
        // 跨过 160(pos=158,m+1=5 ⇒ fed_new=163)⇒ 拍 160
        assert_eq!(decode_boundary_in(158, 163, page, 1), Some(160));
        // 恰好落在边界上(fed_new = 160)也算跨过(状态就在那)—— 但 pos=160 时不算
        assert_eq!(decode_boundary_in(155, 160, page, 1), Some(160));
        assert_eq!(decode_boundary_in(160, 160, page, 1), None);
        // 边界在 pos 之下(本轮未跨)⇒ 不拍
        assert_eq!(decode_boundary_in(161, 168, page, 1), None);
        // 一步跨多个边界(页宽 < 提交行数;现役 page=32 不会发生)⇒ 取最大
        assert_eq!(decode_boundary_in(30, 70, 8, 1), Some(64));
        // 节流:只在页号是 stride 倍数的边界拍(stride=4 ⇒ 页 4/8/12…)
        assert_eq!(decode_boundary_in(158, 163, page, 4), None); // 页 5
        assert_eq!(decode_boundary_in(222, 228, page, 4), None); // 页 7
        assert_eq!(decode_boundary_in(250, 257, page, 4), Some(256)); // 页 8 ✓
        assert_eq!(decode_boundary_in(250, 257, page, 8), Some(256)); // 页 8 ✓(stride 8)
        assert_eq!(decode_boundary_in(186, 193, page, 8), None); // 页 6
        assert_eq!(decode_boundary_in(186, 193, page, 2), Some(192)); // 页 6 ✓(stride 2)
                                                                      // 关(stride=0)/无页(page=0)
        assert_eq!(decode_boundary_in(158, 163, page, 0), None);
        assert_eq!(decode_boundary_in(158, 163, 0, 1), None);
        // 尾首:pos=0 且 fed_new 已过第一页 ⇒ 拍
        assert_eq!(decode_boundary_in(0, 33, page, 1), Some(32));
        assert_eq!(decode_boundary_in(0, 31, page, 1), None);
    }
}

#[cfg(test)]
mod full_chain_slots_tests {
    use super::*;

    /// 缺块 = cache miss，不能把 `Unknown` 上抛成 turn 失败。
    #[test]
    fn missing_block_is_cache_miss() {
        let missing = owl_store::ChainHash::new(0xDEAD_BEEF_DEAD_BEEF);
        let got = full_chain_slots(0, &[missing], |_| {
            Err(owl_store::StoreError::Unknown("missing".into()))
        })
        .expect("缺块不是 Engine 错误");
        assert!(got.is_none(), "缺块时整链 hit 必须不可用");
    }

    /// Host/Disk 是可回灌载体，必须映射成占位槽而不是“不可用”。
    #[test]
    fn host_and_disk_are_pending_slots() {
        let h = owl_store::ChainHash::new(7);
        for carrier in [owl_store::Carrier::Host, owl_store::Carrier::Disk] {
            let got = full_chain_slots(0, &[h], |_| Ok(carrier)).expect("载体查询");
            assert_eq!(got, Some(vec![None]), "carrier={carrier:?}");
        }
    }
}
