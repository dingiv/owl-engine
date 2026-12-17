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
//! - `store` / `draft` / `pending_*` / `bt_owner`：原 `Memory` 字段已直接摊回 Engine；
//! - [`DeviceSet`]：`RankDev` × 1/2 + VLM merged 缓存（logits / 图族 / 相位 /
//!   swap / D2H 读面）；
//! - [`Telemetry`]：`SelectRuntime` + `Housekeeping` + `ImgEvictLedger`
//!   （B 轴 / 保洁 / 删除观测）。
//!
//! `Engine` 只留**跨域编排**（submit / pump / generate / 准入与压力入口）；
//! 各户自己的读写方法在对应模块里实现。四个子户字段公开，调用方直接
//! `engine.store` / `engine.device.xxx()` / `engine.ingress.xxx()` /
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

use owl_iface::contract::DeviceClient;
use owl_models::tokenizer::Tokenizer;

use crate::engine::EngineConfig;
use crate::engine::device::DeviceSet;
use crate::engine::telemetry::Telemetry;
use crate::mem::PendingUnlinks;
use crate::mem::PendingOut;
use owl_store::Store;
use crate::sched::turn::Ingress;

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
/// [`Ingress`] / `store`+`draft` 字段 / [`DeviceSet`] / [`Telemetry`]。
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
    /// 会话/块/快照账房（原 `memory.bank`；直接作为 Engine 字段）。
    pub store: Store,
    /// 草稿 ring 沿用标签账。
    pub(crate) draft_ring: crate::spec::DraftRuntime,
    /// 在飞的下沉命令（原 `memory.host.pending_out`）。
    pub(crate) pending_out: Option<PendingOut>,
    /// 已出账待 unlink 的盘文件队列（原 `memory.host.disk`）。
    pub(crate) pending_unlinks: PendingUnlinks,
    /// 共享持久块表归属 turn（原 `memory.host.bt_owner`）。
    pub(crate) bt_owner: Option<u64>,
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

