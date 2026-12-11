//! Engine:执行态引擎(请求入口;2026-10-01 拆分自 engine.rs §3)。
//!
//! 职责 = turn 生命周期账(submit/close/事件产出)+ pump 主循环
//! (调度/执行分派)。分工:
//! - 决策逻辑 = scheduler.rs(`Engine::schedule`,纯主机侧);
//! - 设备执行 = exec.rs(execute_*/prefill_chunk/采样收口);
//! - 状态块治理 = state.rs(StatePool:KV 池/GDN 格/快照/块表)。
//!
//! # 结构（2026-11-30 clean-code 第二刀）
//!
//! `Engine` 不再直接持 10+ 个散字段，而是四个**有状态子户**：
//! - [`Ingress`]：`TurnLedger`（排队 / 活跃 / 准入 / 事件队列）；
//! - [`Memory`]：`Store` + `HostRuntime` + `DraftRuntime`（会话/块账、宿主短账、
//!   草稿 ring 标签）；
//! - [`DeviceSet`]：`RankDev` × 1/2 + VLM merged 缓存（logits / 图族 / 相位 /
//!   swap / D2H 读面）；
//! - [`Telemetry`]：`SelectRuntime` + `Housekeeping` + `ImgEvictLedger`
//!   （B 轴 / 保洁 / 删除观测）。
//!
//! `Engine` 只留**跨域编排**（submit / pump / generate / 准入与压力入口）；
//! 各户自己的读写方法在对应模块里实现。四个子户字段公开，调用方直接
//! `engine.memory.xxx()` / `engine.device.xxx()` / `engine.ingress.xxx()` /
//! `engine.telemetry.xxx()`，不再经 `Engine` 转一层访问器或转发方法。
//!
//! 子模块文件：
//! - [`admission`]：submit / 会话身份 / 准入保护；
//! - [`api`]：Engine 的请求门面（tokenize + submit 重载 + 配置查询）；
//! - [`store_runtime`]：Store 三钩子（Acquire / Release / Maintain）与池编排；
//! - [`pool_runtime`]：容量腾位 / 快照回灌的短借用运行域；
//! - [`snapshot_runtime`]：边界/游标快照的准入、选槽、镜像与登记（Engine 跨域方法）；
//! - [`turn_runtime`]：abandon / cancel / complete 的终局收口（Engine 跨域方法）；
//! - [`memory`]：驻留域方法（account/checkpoint/eviction/snapshot/transfer/
//!   turn_release/verdict/index 子模块）；
//! - [`eviction`] / [`transfer`]：压力缓解、宿主 staging 预热的薄门面；
//! - [`pump`]：决策单执行 / 池保洁 / `pump` + `generate`；
//! - [`ops`]：步预算 / N4 / 队列拒绝。
//!
//! 并发:M0.5 单槽串行(一次一个 turn 占 0 号槽;GDN 状态 per-turn 零化,
//! KV 由「kv_len 窗口 + 先写后打分」语义天然隔离);真并发随调度层铺开
//! S3 拼批换入,submit/pump 形状不变。

use crate::spec_runtime::DraftHead as _;
use owl_iface::contract::{DeviceClient, ModelError};
use owl_models::tokenizer::Tokenizer;

use crate::engine::EngineConfig;
use crate::scheduler::{SchedulerOutput, StepAction};
use crate::store_hook::{
    Acquire, LoadRequest, Maintain, Release, ReleaseKind, StateAcquire, StoreHook, StoreOutcome,
};
use crate::turn::{Turn, TurnEvent, TurnSpec, TurnSpecState};

type Result<T> = std::result::Result<T, ModelError>;

pub(crate) use crate::host_runtime::PendingOut;

mod admission;
mod api;
mod device;
mod eviction;
mod ingress;
mod memory;
mod ops;
mod pool_runtime;
mod pump;
mod snapshot_runtime;
mod store_runtime;
mod telemetry;
mod transfer;
mod turn_runtime;

pub use device::DeviceSet;
pub(crate) use device::{PpInflight, PpP2p, PpPipe};
pub use ingress::Ingress;
pub use memory::Memory;
pub(crate) use pool_runtime::PoolRuntime;
pub use telemetry::Telemetry;

// Store 钩子的请求/回执类型在 `store_hook.rs`；唯一执行臂是
// [`Engine::store_hook`]。旧 `Node` 四变体已于 2026-10-25 Phase 1
// 收编为 `StoreHook::{Acquire, Release, Maintain}`。

/// **KV 磁盘 checkpoint 的一次结果**（S6.2；诊断/日志面）。
///
/// 三数分开记是必要的：`dev_blocks` 走 D2H（贵，受 PCIe 限），`host_blocks`
/// 只是内存拷贝（便宜）——"为什么这次慢"只能从这两个数的比例看出来。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct CheckpointStats {
    /// 从设备只读 D2H 后写盘的块数
    pub dev_blocks: usize,
    /// 从宿主副本直接写盘的块数
    pub host_blocks: usize,
    /// 实际写入字节（KV 块；快照另记）
    pub bytes: usize,
    /// 尾部边界快照是否落盘（0/1）
    pub snap_disk: bool,
}

impl CheckpointStats {
    /// 本次写入的块数。
    pub fn blocks(&self) -> usize {
        self.dev_blocks + self.host_blocks
    }
}

/// **主动 checkpoint 的内部节奏**（不是配置键）。
///
/// 磁盘层一旦启用（`disk_pool_size>0` + `disk_dir`），空闲拍就按本策略
/// 自动复制已算好的 KV，供重启召回。`step_bytes` 只限制**单次空闲拍**
/// 的复制量，避免长链一次写几 GiB 占住主泵；`min_gap` 限制空闲拍的
/// 磁盘写频率。二者都不参与准入/压力卸载。
///
/// `step_bytes = 0` 仅供测试关闭该路径；生产缺省 = 64 MiB / 5s。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CheckpointPolicy {
    /// 单次空闲拍最多复制的字节数。
    pub step_bytes: usize,
    /// 两次主动 checkpoint 的最小间隔。
    pub min_gap: std::time::Duration,
}

impl Default for CheckpointPolicy {
    fn default() -> Self {
        Self {
            step_bytes: 64 << 20,
            min_gap: std::time::Duration::from_secs(5),
        }
    }
}

/// 步级探针开关(诊断面;结构纯数据,Default = 全关)。
/// **入口侧构造器** = [`StepProbes::from_config`](server config/测试用例
/// 专用);引擎内部零 env 读取,经 EngineKnobs.probes 显式传入。
/// 新增探针在此登记,禁止 exec 每步读 env。
#[derive(Clone, Copy, Debug, Default)]
pub struct StepProbes {
    /// OWL_STEP_PROFILE(逐相计时)
    pub step_profile: bool,
    /// `[probes] moe_audit`：turn 末 MoE 换页审计行（只读）
    pub moe_audit: bool,
    /// OWL_GDN_DUMP(GDN 行画像)
    pub gdn_dump: bool,
    /// OWL_DEBUG(通用诊断:kv-dump/logits-dump/sample-dump)
    pub debug: bool,
    /// B4:OWL_SPEC_DEGRADE_AFTER(m=0 连击降级阈值;0 = 禁用)
    pub degrade_after: usize,
    /// B4:OWL_SPEC_PROBE_EVERY(降级期探测周期 token 数,失败 ×2 退避)
    pub probe_every: usize,
    /// GDN 分派门控打印(原 OWL_TRACE_GATE 层内直读 → ForwardCtx 注入)
    pub trace_gate: bool,
    /// E3 收编(原热路径散落 var_os;boot 解析一次):DFlash2 诊断/回退族
    pub dflash_probe: bool,
    /// 草稿逐位追踪（只打已在关键路径读回的 draft/accept 账；TP2 可用）
    pub draft_trace: bool,
    /// **MTP 草稿链 KV 指纹**（`[probes] mtp_chain_hash`；链 KV 逐位门的量具）
    pub mtp_chain_hash: bool,
    /// **MTP 图步种子拷贝前探针**（`[probes] mtp_step_peek`；每步一次 D2H+同步）
    pub mtp_step_peek: bool,
    /// **深度阶梯判定轨迹**（每轮一行；只读 host 账，零 dtoh/sync）
    pub ladder_trace: bool,
    /// **逐层 FNV 定位面**（`[probes] layer_fnv`；原 `OWL_DIAG_LAYER_FNV` env）
    pub layer_fnv: bool,
    /// **M2 合批竞态二分**（见 `ProbesCfg`；只加 dtoh/sync）
    pub m2_diag_verify: bool,
    pub m2_diag_stage: bool,
    pub m2_diag_rows: bool,
    /// **强制 eager fold**（fold 路径恒等门用；生产恒 false）
    pub force_eager_fold: bool,
    /// **强制 eager MTP 草稿步**（越界归因用；生产恒 false）
    pub force_eager_mtp_step: bool,
    /// 渲染后 prompt 落盘诊断(原 OWL_PROMPT_DUMP;2026-10-15 收编)
    pub prompt_dump: bool,
    /// KV 页差分落点(原 OWL_KV_DUMP,同上收编)
    pub kv_dump_at: Option<usize>,
    /// 解释器活性收尾归因打印(原 `OWL_LIVE_DIAG`)
    pub live_diag: bool,
    /// 层间 prefill bisect(诊断;只回读 token 512 行)
    pub prefill_bisect: bool,
    // 2026-10-27 配置面剪枝:一次性排障旗标(ck/mfact/view-hash/propose-eager/
    // dflash-*/gdn_dbg/pf_fence/B 轴六件)已随 `[probes]` 一起退役。
}

impl StepProbes {
    /// **入口侧组装器**:自全量配置对象显式组装(引擎内部零 env 读取)
    pub fn from_config(cfg: &owl_shared::config::OwlConfig) -> Self {
        let p = &cfg.probes;
        Self {
            step_profile: p.step_profile,
            moe_audit: p.moe_audit,
            gdn_dump: p.gdn_dump,
            // 配置单源（F-03）：`[probes] debug`；不再读 `OWL_DEBUG`。
            debug: p.debug,
            degrade_after: cfg.spec.degrade_after,
            probe_every: cfg.spec.probe_every,
            trace_gate: p.trace_gate,
            dflash_probe: p.dflash_probe,
            draft_trace: p.draft_trace,
            mtp_chain_hash: p.mtp_chain_hash,
            mtp_step_peek: p.mtp_step_peek,
            ladder_trace: p.ladder_trace,
            layer_fnv: p.layer_fnv,
            m2_diag_verify: p.m2_diag_verify,
            m2_diag_stage: p.m2_diag_stage,
            m2_diag_rows: p.m2_diag_rows,
            force_eager_fold: p.force_eager_fold,
            force_eager_mtp_step: p.force_eager_mtp_step,
            prompt_dump: p.prompt_dump,
            // ⚠️ `0` = 关(与 full.toml 的文档口径一致):`Option` 会把 toml 的
            // `kv_dump_at = 0` 解析成 **Some(0)** —— 那意味着"每个请求 pos 0
            // 各 d2h 一页",是纯税(2026-10-27 配置面 review 抓到的现役 bug)。
            // 配置单源（F-03）：`[probes] kv_dump_at`；不再读 `OWL_KV_DUMP`。
            kv_dump_at: p.kv_dump_at.filter(|v| *v > 0),
            live_diag: p.live_diag,
            prefill_bisect: p.prefill_bisect,
        }
    }
}

/// `/tokenize` 应答面(G5③;引擎侧唯一产地:token 序列 + 上下文上限)
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TokenizeReply {
    pub tokens: Vec<u32>,
    /// 本档正文长度上限(token;服务面字段名 `max_model_len`)
    pub max_context_length_tokens: usize,
}

/// 执行态引擎(请求入口)。
///
/// # 结构(2026-10-14 拆万能袋 → 2026-10-21 收户)
///
/// 本体只留**跨域编排**要抓的把手；状态入四个有状态子户
/// [`Ingress`] / [`Memory`] / [`DeviceSet`] / [`Telemetry`]。
///
/// 纪律：子户字段 `pub(crate)` 只供 `engine` crate 内执行面借用；crate 外
/// 四个子户字段公开；单域方法直接调子户，跨域方法才留 `Engine`。
/// `Engine` 自身不再为每个域方法写一层转发 —— 直接调子户。
///
/// 生命周期分层:turn 域状态住 ActiveTurn(随 turn 生死);引擎级
/// spec 状态住 SpecRuntime(跨 turn)—— 两层不混居(2026-10-10
/// 生命周期收口教训)。
pub struct Engine<D: DeviceClient> {
    /// boot 期事实(只读;写入只在构造期)
    pub(crate) boot: BootCtx,
    /// 请求入口域（排队 / 活跃 / 准入 / 事件队列）。
    pub ingress: Ingress,
    /// 驻留域（会话/块账房 + 宿主短账 + 草稿 ring 标签）。
    pub memory: Memory,
    /// 执行设备域（rank0 / peer / VLM merged 缓存）。
    pub device: DeviceSet<D>,
    /// 观测域（B 轴 / 保洁 / 删除观测）。
    pub telemetry: Telemetry,
    /// 测试专用故障注入：plan 后、begin 前删掉 restore 快照（A7）。
    #[cfg(test)]
    pub(crate) fault_drop_restore_after_plan: bool,
    /// 测试专用故障注入：capture 选到 victim 后、处置前把它删掉（A7）。
    #[cfg(test)]
    pub(crate) fault_drop_capture_victim: bool,
}

/// **前缀无感删除的观测账**(进程内;`Default` = 从未吸收过删除)。
#[derive(Default, Debug, Clone)]
pub struct ImgEvictLedger {
    /// 累计吸收次数(一次 turn 最多一次)
    pub absorbed: u64,
    /// 最近一次的决策事实(`None` = 还没吸收过)
    pub last: Option<ImgEvictTrace>,
}

/// 最近一次删除的事实(G1 机械门 / 运维取证用)。
///
/// 字段目前只被引擎门与未来 `/debug/*` 面板读取;生产热路径不读 ⇒ 这里显式
/// 允许 dead_code(它是**观测面**的事实契约,不是死代码)。
#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct ImgEvictTrace {
    /// 删除区间(旧 token 坐标;页对齐)
    pub a: usize,
    /// 删除区间终点(不含;整页数)
    pub b: usize,
    /// 复用后缀的整块数
    pub keep_blocks: usize,
    /// 快照重挂条数(设备 + 宿主;盘层异步另计)
    pub rekeyed: usize,
}

/// **boot 期定型、运行期只读**的事实。
///
/// 为什么单独立户:配置/分词器/探针/boot 序号原来各占一个字段,被 ~150 个
/// 方法随手读 —— 但它们**没有写入者**(`cfg`/`tok`/`probes` 在运行期零赋值)。
/// 收成只读结构后,"谁能改运行态"的边界在类型上就看得见:
/// 要 `&mut` 的只有 turns / bank / sel / hk / dev / peer。
/// **会话生命周期过期的唯一作用域**（2026-12-01 API 收敛）。
///
/// `Whole` = 整个 session；`Above` = 保留 [0, keep_tokens) 的 KV+快照锚点，
/// 之后成对过期；`ZeroReuse` = 同 session 的新 prompt 零复用，只回收旧前缀。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ExpireScope {
    Whole,
    Above { keep_tokens: usize },
    ZeroReuse,
}

pub(crate) struct BootCtx {
    pub(crate) cfg: EngineConfig,
    pub(crate) tok: Tokenizer,
    pub(crate) probes: StepProbes,
    /// 消息开启标记的 token 序列（`[store].snap_msg_delim` 或模型
    /// `ChatFormat.im_open` 在 boot 期 tokenize 的结果；只读）。
    pub(crate) msg_open_ids: Vec<u32>,
    /// boot 序号(metrics 打点命名空间;进程内自增,b1/b2…)
    pub(crate) seq: u64,
}

/// **压力信号**（store 自持的类型；这里只做别名，避免调用点全改）。
pub(crate) use owl_store::PressureSignals;

/// 生成相位 spec 档位（只用于 `generation_target_for` 的纯算式）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GenerationKind {
    None,
    Mtp,
    DFlash2,
}

/// **一个 pump 步内生成相位可能长到的最远 token 位**（纯函数；Phase 2）。
///
/// - 裸 decode / Dumb：`pos + d + 1`（verify 行）；
/// - MTP：`pos + 2d`（verify + 轮末 propose `pos+m+d`，`m ≤ d`）；
/// - DFlash2：`pos + 2d + 2`（propose `fp+block`，`fp=pos+m+1`、
///   `block=d+1`、`m ≤ d`）。
fn generation_target_for(pos: usize, depth: usize, kind: GenerationKind) -> usize {
    if depth == 0 {
        return pos.saturating_add(1);
    }
    match kind {
        GenerationKind::DFlash2 => pos
            .saturating_add(depth.saturating_mul(2))
            .saturating_add(2),
        GenerationKind::Mtp => pos.saturating_add(depth.saturating_mul(2)),
        GenerationKind::None => pos.saturating_add(depth).saturating_add(1),
    }
}

/// **准入 alloc 面的 token 上界**(纯函数;与 `step_need`/`generation_target` **同一口径**)。
///
/// 为什么不能只算 `prompt + max_new`(2026-10-28 实测 `grant 额度不足` 的根因):
/// 产出预算约束的是**发射**位置(`pos ≤ prompt + max_new − 1`),但块表在
/// **最后一个 spec 轮**还要覆盖 verify 行与轮末 propose 链 —— 它们的位号
/// 翻过产出预算继续长(`pos + 2·depth + 2`,DFlash2)。旧 alloc 面按
/// `prompt + max_new` 折算页宽,恰好在"块边界对齐"的 prompt 上少算 1 页:
/// 111340 + 16 tok ⇒ 旧 3480 槽,实需 3481 槽 ⇒ 生成到第 12 个 token 时
/// 撞 `grant 额度不足` 而**整发 500**(台账 `26-10-28-位置定谳与三修` 同卷日志)。
///
/// 因此 alloc 面 = `generation_target_for(最后一个产出位)`，让"预留面"与
/// "增长面"共用同一个上界函数 —— 两处各算一次就是下一次同类事故。
fn chain_alloc_tokens(
    prompt_tokens: usize,
    max_new: usize,
    depth: usize,
    kind: GenerationKind,
) -> usize {
    let last_pos = prompt_tokens.saturating_add(max_new).saturating_sub(1);
    generation_target_for(last_pos, depth, kind)
}

/// **生成预算的最小保留量**(tok):剩余额度低于它 = 真溢出(连一个像样的
/// 工具调用/短答都放不下)⇒ 拒绝,让客户端压缩上下文。
///
/// 取 1024:pi 的工具调用单轮实测 200-500 tok(含 reasoning 可到 1k+),1k 是
/// "还能干活"的下限;低于它就算跑起来也是半截输出。
pub const _MIN_GEN_TOKENS: usize = 1024;

/// **预算收缩**(纯函数;2026-10-15;同日修复回归:下限检查误杀小预算档):
/// `base + max_new ≤ max_context_length` 是 KV 槽位硬约束,但**不因此拒绝** ——
/// 先按剩余额度收缩生成长度。
///
/// 语义两段(顺序有义,勿倒):
/// ① **请求本来就装得下 ⇒ 原样放行**(下限 `_MIN_GEN_TOKENS` 只约束
///    "需要收缩"的场景;曾无条件先查下限 ⇒ max_context_length < 1024 的档位
///    任何 submit 必拒 —— 全部 spec e2e 小预算门被误杀的根因);
/// ② 装不下 ⇒ 收缩:`room = max_context_length − base`;`room < _MIN_GEN_TOKENS`
///    ⇒ `Err((base, max_new))`(真溢出,客户端压缩上下文),否则
///    `Ok(room)`(此时 room < max_new,即收缩后额度)。
/// 单调毫秒（`SystemTime`；时钟回拨兜底为 0 —— 只用于排队时长/诊断，不参与语义）
pub(crate) fn now_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// 预算收缩
pub fn budget_clamp(
    base: usize,
    max_new: usize,
    max_context_length: usize,
) -> std::result::Result<usize, (usize, usize)> {
    if base.saturating_add(max_new) <= max_context_length {
        return Ok(max_new);
    }
    let room = max_context_length.saturating_sub(base);
    if room < _MIN_GEN_TOKENS {
        return Err((base, max_new));
    }
    Ok(room)
}

/// **位置压实判定**（图片 leave-gap 的位置空洞用尽）。
///
/// `pos_hi` = 本 turn 已用到的最大 rope 位置（0 基）。本 turn 还要生成
/// `max_new` 枚 token ⇒ 会用到 `pos_hi+1 ..= pos_hi+max_new`；rope 表合法下标
/// 是 `0..pos_cap-1` ⇒ 安全条件 `pos_hi + max_new < pos_cap`。
///
/// 违反 ⇒ **本 turn 必须先压实**（位置账归零重算），否则核会越界读 rope 表
/// （`rope_f32.cu` 对 pos 无边界检查）。正常（非 gap）会话不可能触发：
/// token 预算保证 `pos_hi = n_tokens ≤ max_context_length < pos_cap`。
pub fn needs_consolidation(pos_hi: i32, max_new: usize, pos_cap: usize) -> bool {
    let pos_hi = pos_hi.max(0) as usize;
    pos_hi.saturating_add(max_new) >= pos_cap
}

/// **半表行拼接**（P1.1 词表切；纯函数 —— 判据可单测）：
/// `[rows, half] × 2 → [rows, 2·half]`。
///
/// 列序 = **全局词表序**：rank0 持低半、rank1 持高半
/// （`TpPlan::shard_range` 语义 ⇒ `build_shard_pass` 给 rank0 的 span 从 0 起），
/// 故逐行 `a ++ b`。
///
/// 响亮拒：两半长度不等 / 不是半表宽的整倍（形状不符就拼接了
/// = 静默错词，比拒启难查一百倍）。
pub(crate) fn concat_head_rows(a: &[f32], b: &[f32], half: usize) -> crate::Result<Vec<f32>> {
    if half == 0 || a.len() != b.len() || !a.len().is_multiple_of(half) {
        return Err(owl_iface::contract::ModelError::EngineInvariant {
            what: format!(
                "词表切拼接：形状不符（半表宽 {half} / 本端 {} / 对端 {}）",
                a.len(),
                b.len()
            ),
        });
    }
    let rows = a.len() / half;
    let mut out = Vec::with_capacity(a.len() * 2);
    for r in 0..rows {
        out.extend_from_slice(&a[r * half..(r + 1) * half]);
        out.extend_from_slice(&b[r * half..(r + 1) * half]);
    }
    Ok(out)
}

/// **候选合并**（P1.1 × P2.1；纯函数 —— 判据可单测）：两 rank 各 `[rows, K]`
/// 值/索引 → **全局 top-K**。
///
/// - rank1（peer）的索引是**半表域** ⇒ 全局 id = 局部 id + `half`（rank0 低半）；
/// - 排序律与核同：**值降序、平局取小 id**（`topk` 族的既有语义）；
/// - 正确性依据：全局 top-K ⊆ 两半各自 top-K 的并集（截断性质）。
///
/// 响亮拒：形状不符（行数/K 不一致 / 长度不是 rows*K）。
pub(crate) fn merge_topk_two_halves(
    vals_a: &[f32],
    ids_a: &[f32],
    vals_b: &[f32],
    ids_b: &[f32],
    rows: usize,
    k: usize,
    half: usize,
) -> crate::Result<(Vec<f32>, Vec<u32>)> {
    let want = rows * k;
    if k == 0
        || vals_a.len() != want
        || vals_b.len() != want
        || ids_a.len() != want
        || ids_b.len() != want
    {
        return Err(owl_iface::contract::ModelError::EngineInvariant {
            what: format!(
                "候选合并：形状不符（rows {rows} k {k} / a {}/{} b {}/{}）",
                vals_a.len(),
                ids_a.len(),
                vals_b.len(),
                ids_b.len()
            ),
        });
    }
    let mut out_v = Vec::with_capacity(want);
    let mut out_i = Vec::with_capacity(want);
    let mut cand: Vec<(f32, u32)> = Vec::with_capacity(2 * k);
    for r in 0..rows {
        cand.clear();
        for j in 0..k {
            let ia = ids_a[r * k + j];
            if ia.is_finite() {
                cand.push((vals_a[r * k + j], ia as u32));
            }
            let ib = ids_b[r * k + j];
            if ib.is_finite() {
                cand.push((vals_b[r * k + j], ib as u32 + half as u32));
            }
        }
        // 值降序；平局取小 id（与核的 topk 语义同律）
        cand.sort_by(|x, y| {
            y.0.partial_cmp(&x.0)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(x.1.cmp(&y.1))
        });
        for &(v, i) in cand.iter().take(k) {
            out_v.push(v);
            out_i.push(i);
        }
    }
    Ok((out_v, out_i))
}

/// **提交边界的错误面**（2026-11-16 P3）。
///
/// 为什么需要：服务面要按「是不是准入拒绝」选 HTTP 语义（429 + `Retry-After`
/// vs 400/500）。旧做法 = 解析 `admission:<code> retry_ms=<n>` 错误串 —— 那是
/// 人读文本，改一个字就静默改变协议行为。现在拒绝在产生点结构化。
#[derive(Clone, Debug)]
pub enum SubmitError {
    /// 准入拒绝（服务面翻 429）
    Rejected(crate::turn::AdmissionReject),
    /// 其余错误（原样；`Display` 与旧口径一致）
    Engine(ModelError),
}

impl SubmitError {
    /// 退回旧错误面（`ModelError::Msg`，文案 = 结构化拒绝的 `Display`）。
    pub fn into_model_error(self) -> ModelError {
        match self {
            Self::Rejected(r) => ModelError::Msg(r.to_string()),
            Self::Engine(e) => e,
        }
    }

    /// 转成 turn 事件面（`Rejected`/`Failed` 的 `err` 字段）。
    pub fn into_turn_error(self) -> crate::turn::TurnError {
        match self {
            Self::Rejected(r) => crate::turn::TurnError::rejected(r),
            Self::Engine(e) => crate::turn::TurnError::new(e.to_string()),
        }
    }

    /// 结构化拒绝（非准入错误 = `None`）。
    pub fn reject(&self) -> Option<&crate::turn::AdmissionReject> {
        match self {
            Self::Rejected(r) => Some(r),
            Self::Engine(_) => None,
        }
    }
}

impl std::fmt::Display for SubmitError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Rejected(r) => f.write_str(&r.to_string()),
            Self::Engine(e) => std::fmt::Display::fmt(e, f),
        }
    }
}

impl From<ModelError> for SubmitError {
    fn from(e: ModelError) -> Self {
        Self::Engine(e)
    }
}

impl From<owl_store::StoreError> for SubmitError {
    fn from(e: owl_store::StoreError) -> Self {
        // store 侧已有 `From<StoreError> for ModelError`(唯一换算在 store)
        Self::Engine(e.into())
    }
}

// ── 功能子模块（2026-11-30 clean-code：Engine 按功能/状态域拆分）──

#[cfg(test)]
mod topk_merge_tests {
    //! P1.1 候选合并单测（纯）
    use super::merge_topk_two_halves;

    /// rank0 低半 ++ rank1 高半：跨半的全局前三正确（含 id 偏移）
    #[test]
    fn merges_across_halves_with_offset() {
        // rows=1, k=2, half=100
        let va = [5.0, 1.0];
        let ia = [3.0, 4.0];
        let vb = [9.0, 2.0];
        let ib = [7.0, 8.0];
        let (v, i) = merge_topk_two_halves(&va, &ia, &vb, &ib, 1, 2, 100).unwrap();
        assert_eq!(i, vec![107, 3], "全局 id = 局部 + half（rank1）");
        assert_eq!(v, vec![9.0, 5.0]);
    }

    /// 平局取小 id（与核同律）
    #[test]
    fn ties_prefer_smaller_id() {
        let va = [1.0];
        let ia = [5.0];
        let vb = [1.0];
        let ib = [2.0]; // 全局 102
        let (_, i) = merge_topk_two_halves(&va, &ia, &vb, &ib, 1, 1, 100).unwrap();
        assert_eq!(i, vec![5], "平局 ⇒ 小 id 在前");
    }

    /// 非有限值（空候选槽）被跳过
    #[test]
    fn skips_non_finite() {
        let va = [f32::NEG_INFINITY, 3.0];
        let ia = [0.0, 9.0];
        let vb = [1.0, 2.0];
        let ib = [0.0, 1.0];
        let (_, i) = merge_topk_two_halves(&va, &ia, &vb, &ib, 1, 2, 100).unwrap();
        assert_eq!(i, vec![9, 101]);
    }

    /// 多行各自独立 + 形状不符响亮拒
    #[test]
    fn rows_independent_and_rejects_malformed() {
        let (va, ia) = ([3.0, 2.0], [1.0, 2.0]);
        let (vb, ib) = ([4.0, 1.0], [1.0, 2.0]);
        let (v, _) = merge_topk_two_halves(&va, &ia, &vb, &ib, 2, 1, 10).unwrap();
        assert_eq!(v, vec![4.0, 2.0], "行 0 取 B/行 1 取 A");
        assert!(merge_topk_two_halves(&va[..1], &ia, &vb, &ib, 2, 1, 10).is_err());
        assert!(merge_topk_two_halves(&va, &ia, &vb, &ib, 2, 0, 10).is_err());
    }
}

#[cfg(test)]
mod head_concat_tests {
    //! P1.1 半表拼接单测（纯）
    use super::concat_head_rows;

    /// 单行：rank0 低半 + rank1 高半 = 全局词表序
    #[test]
    fn single_row_low_then_high() {
        let a = [1.0, 2.0, 3.0];
        let b = [4.0, 5.0, 6.0];
        assert_eq!(
            concat_head_rows(&a, &b, 3).unwrap(),
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        );
    }

    /// 多行（verify 形状）：每行各自拼接，不串行
    #[test]
    fn rows_concat_independently() {
        // rows = 2, half = 2
        let a = [1.0, 2.0, 3.0, 4.0]; // 行0=[1,2] 行1=[3,4]
        let b = [10.0, 20.0, 30.0, 40.0];
        assert_eq!(
            concat_head_rows(&a, &b, 2).unwrap(),
            vec![1.0, 2.0, 10.0, 20.0, 3.0, 4.0, 30.0, 40.0]
        );
    }

    /// 响亮拒：长度不等 / 非整倍 / 半表宽 0
    #[test]
    fn rejects_malformed() {
        assert!(concat_head_rows(&[1.0, 2.0], &[3.0], 2).is_err());
        assert!(concat_head_rows(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0], 2).is_err());
        assert!(concat_head_rows(&[], &[], 0).is_err());
    }
}

#[cfg(test)]
mod budget_tests {
    //! 预算收缩单测(纯;工作区 pi 场景的实际数字)
    use super::{budget_clamp, _MIN_GEN_TOKENS};

    /// **位置压实触发边界**（2026-11-08 图片 gap 预留）：
    /// 安全条件 = `pos_hi + max_new < pos_cap`；`==` 已越界。
    #[test]
    fn consolidates_only_when_positions_would_overflow() {
        use super::needs_consolidation;
        // 262144 ctx + 0.5 预留 = 393216；leading gap 用到 393200 时：
        assert!(
            needs_consolidation(393_200, 16, 393_216),
            "末位 393216 越界"
        );
        assert!(
            !needs_consolidation(393_200, 15, 393_216),
            "末位 393215 安全"
        );
        // 边界：末位 = pos_cap-1 安全；= pos_cap 触发
        assert!(!needs_consolidation(98, 1, 100), "末位 99 安全");
        assert!(needs_consolidation(99, 1, 100), "末位 100 越界");
        assert!(!needs_consolidation(99, 0, 100), "prompt 末位 99 安全");
        assert!(needs_consolidation(100, 0, 100), "prompt 本身已越界");
        // 非 gap 会话：pos_hi = n_tokens ≤ max_context_length < pos_cap ⇒ 永不触发
        assert!(!needs_consolidation(262_144, 0, 393_216));
        // 负数/异常账不得 panic，按 0 处理
        assert!(!needs_consolidation(-5, 0, 10));
    }

    #[test]
    fn clamps_instead_of_rejecting() {
        // 工作区实测:prompt 26446 + 请求 8192 ⇒ 32768 装不下 → 收缩到 6322
        assert_eq!(budget_clamp(26446, 8192, 32768), Ok(32768 - 26446));
        // 装得下 ⇒ 原样(不动客户端请求)
        assert_eq!(budget_clamp(12723, 8192, 32768), Ok(8192));
        // 边界:刚好 = max_context_length ⇒ 可用 0 …… 但 0 < 下限 ⇒ 拒
        assert_eq!(budget_clamp(32768, 8192, 32768), Err((32768, 8192)));
        // 剩余恰好 = 下限 ⇒ 放行(边界语义:≥ 下限即可)
        assert_eq!(
            budget_clamp(32768 - _MIN_GEN_TOKENS, 8192, 32768),
            Ok(_MIN_GEN_TOKENS)
        );
        // 剩余 = 下限 − 1 ⇒ 拒(真溢出,客户端该压缩)
        assert_eq!(
            budget_clamp(32768 - _MIN_GEN_TOKENS + 1, 8192, 32768),
            Err((32768 - _MIN_GEN_TOKENS + 1, 8192))
        );
        // base 已 ≥ max_context_length(saturating)⇒ 拒,不 panic
        assert!(budget_clamp(99999, 8192, 32768).is_err());
        // 回归门(2026-10-15):**装得下 ⇒ 原样放行**,下限不倒查 ——
        // 小预算档(max_context_length < 1024)曾被无条件下限检查误杀,全部
        // spec e2e 门(spec_identity_gate 128 / awq27b 1024 / …)假红
        assert_eq!(budget_clamp(18, 48, 128), Ok(48));
        assert_eq!(budget_clamp(52, 16, 1024), Ok(16));
        assert_eq!(budget_clamp(0, 48, 64), Ok(48));
        // 装不下且 room < 下限 ⇒ 仍拒(round4 真溢出语义不变)
        assert_eq!(budget_clamp(18, 4096, 128), Err((18, 4096)));
    }
}

#[cfg(test)]
mod generation_target_tests {
    use super::{chain_alloc_tokens, generation_target_for, GenerationKind};

    /// Phase 2 的预留上界必须覆盖“verify + 轮末 propose”两段增长；
    /// 这些数字与 `draft.rs` 的 `fp/block`、`pos+m+depth` 同源。
    #[test]
    fn pins_spec_round_growth_upper_bounds() {
        let pos = 100usize;
        let d = 7usize;
        assert_eq!(
            generation_target_for(pos, 0, GenerationKind::DFlash2),
            pos + 1,
            "depth=0 ⇒ 只有当前 token"
        );
        assert_eq!(
            generation_target_for(pos, d, GenerationKind::None),
            pos + d + 1,
            "裸 decode / Dumb = verify 行"
        );
        assert_eq!(
            generation_target_for(pos, d, GenerationKind::Mtp),
            pos + 2 * d,
            "MTP = verify + propose pos+m+d"
        );
        assert_eq!(
            generation_target_for(pos, d, GenerationKind::DFlash2),
            pos + 2 * d + 2,
            "DFlash2 = fp+block，m≤d"
        );
    }

    /// **alloc 面必须覆盖 spec 滑越**（2026-10-28 `grant 额度不足` 回归门）。
    ///
    /// 实测失败现场：`prompt=111340 / max_new=16 / depth=7 / DFlash2 /
    /// page=32`。最后一个产出位 = 111355，最后一个 spec 轮还要滑到
    /// `111355 + 16 = 111371` ⇒ 实需 `ceil(111371/32) = 3481` 槽；
    /// 旧式 `ceil((prompt+max_new)/32)` 只给 3480 ⇒ 生成到第 12 个 token 撞墙。
    #[test]
    fn alloc_face_covers_spec_round_overflow() {
        let (prompt, max_new, d, page) = (111_340usize, 16usize, 7usize, 32usize);
        let naive = prompt.saturating_add(max_new).div_ceil(page);
        let alloc = chain_alloc_tokens(prompt, max_new, d, GenerationKind::DFlash2).div_ceil(page);
        assert_eq!(naive, 3480, "旧式（少一页）");
        assert_eq!(alloc, 3481, "上界必须含 verify+propose 滑越");
        // 裸 decode（depth = 0）不滑越：与旧式**逐位相等**（不得白涨池占用）。
        for (p, m) in [(0usize, 1usize), (32, 32), (4096, 512), (111_340, 16)] {
            let alloc0 = chain_alloc_tokens(p, m, 0, GenerationKind::None).div_ceil(page);
            assert_eq!(
                alloc0,
                p.saturating_add(m).div_ceil(page).max(1),
                "depth=0 时 alloc 面 = 旧式（{p}+{m}）"
            );
        }
    }
}
