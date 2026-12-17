// 引擎面:构造(资源绑定,零执行)→ ModelLoader(模型装载)→
// run(装配 GraphPlan + warmup,进入执行态)→ submit/pump(turn 流)。
//
// 生命周期(用户裁决 2026-09-26):
// 1. [`EngineBuilder::new`] / [`EngineBuilder::on`] —— 构造:设备绑定 + 容量参数,
//    **不执行**;
// 2. [`EngineBuilder::loader`] —— 面向上层的 [`ModelLoader`]:模型(权重 +
//    tokenizer + rope)按 spec 声明装载;
// 3. [`EngineBuilder::run`] —— 模型交引擎:状态块/槽/GraphPlan 组建 + warmup,
//    返回执行态 [`Engine`](仍不跑任何 turn);
// 4. [`Engine::submit`] —— 提交 turn(非阻塞入队);
//    [`Engine::pump`] —— 推进到下一个事件点(`Idle` = 队列排空)。
//
// 依赖分工:models 主依赖零后端(纯声明层);**engine 主依赖 owl-cuda**
// —— 绑定设备本就是引擎职责,`EngineBuilder::on` 保留任意 DeviceClient 注入
// (CPU 测试/自定义后端)。
//
// **会话接线(S0/S1,2026-09-26)**:SessionTable 入引擎 ——
// `submit_session(Some(id), …)` = 连续会话(同会话跳过 GDN 重置；
// 可复用面由 store 内容树回答，历史守卫失配回退全量)；
// `submit(None)` = 临时会话终了即焚,行为同 M0.5(每 turn 全量重算)。
//
// # 模块地图(2026-10-01 拆分;原单文件 1782 行 → 六户)
//
// - [`crate::engine`](self):EngineBuilder 构造面 + `run()` 装配(状态块经
//   StatePool、图闭包、GraphPlan warmup)
// - [`crate::loader`]:LoadedModel + ModelLoader(spec 声明驱动装载)
// - [`crate::running`]:Engine(turn 账 + submit/pump/generate)
// - [`crate::scheduler`]:调度决策词汇 + `schedule()` 纯主机侧决策
// - [`crate::exec`]:执行器(设备侧照办)+ 采样收口 + decode_delta
// - [`crate::state`]:StatePool 设备状态块治理(KV 池/GDN 格/快照/块表)

use std::sync::Arc;

use owl_cuda::{DeviceSelector, GpuClient};
use owl_iface::contract::{DeviceClient, ModelError, VramSnapshot};
use owl_iface::handle::{AssetClass, DeviceHandle, Owner};
use owl_models::layers::rope::Rope;
use owl_models::model::ModelSpec;

use crate::graph::{FleetBoot, GraphFleet};
use crate::loader::{LoadedModel, ModelLoader, RankModel};
use crate::spec::{SpecBootInput, SpecMode, SpecRuntime};
use crate::mem::{ModelDims, StatePool};
use owl_models::model::CausalModel;

#[path = "parallel/device.rs"]
mod device;
#[path = "parallel/state.rs"]
mod state;
#[path = "debug/telemetry.rs"]
mod telemetry;

pub use device::DeviceSet;
pub(crate) use device::{PpInflight, PpP2p, PpPipe};
pub use state::{Engine, TokenizeReply};
pub(crate) use state::{
    BootCtx, CheckpointPolicy, CheckpointStats, ImgEvictLedger, ImgEvictTrace, StepProbes,
};
pub use telemetry::Telemetry;

type Result<T> = std::result::Result<T, ModelError>;

/// **prefill 尾块合并**（tokens；0 = 不合并）。
///
/// 2026-11-16：`[runtime] prefill_tail_merge` 键已删 —— 合并与否取决于
/// **prefill 的激活工作区预算**（2048+512 = 2560 会贴 OOM 边）。
/// 2026-11-26：1024 块档（3080 现役）启用 128，让 1036/1068 这类
/// “整块 + 十几 token”并成一块，省掉尾块固定税；2048 档仍由
/// `scheduler::prefill_tail_merge_for` 门回 0，不做未复测的越界。
pub const PREFILL_TAIL_MERGE: usize = 128;

/// **生成相位页边界快照的页步长**（1 = 每个页边界一拍）。
///
/// 2026-11-17：`[store.gdn] snap_decode_stride` 键退休。它是拍摄节流，
/// 不是容量；唯一消费者是前缀复用（`prefix_cache && snap_device_slots > 0`），
/// 没有按档调节的真实需求。保留常数是为了让 `decode_boundary_in` 的
/// 节流语义仍有单一产地。
pub const DECODE_SNAP_STRIDE: usize = 1;

/// **消息边界切块最小步长**（token；0 = 不设下限）。
///
/// 2026-11-17：`[store.gdn] snap_msg_min_span` 键退休。全档实测 0，
/// 推荐值本来就是“不设下限”；设正数会让贴近 chunk 起点的 system 前缀
/// 被跳过，反而丢复用面。
pub const SNAP_MSG_MIN_SPAN: usize = 0;

/// **DFlash2 草稿 q 的 logit 缩放**（1.0 = 原律）。
///
/// 2026-11-17：`[spec] q_alpha` 键退休。真机 A/B 已定谳：把 q 摊平只会掉 AL，
/// 生产值就是 1.0；内部仍保留参数供 `DraftQ`/单测使用。
pub const DRAFT_Q_ALPHA: f32 = 1.0;

/// **DFlash2 草稿 q 的均匀地板**（0.0 = 不加）。
///
/// 2026-11-17：`[spec] q_floor` 键退休；与 [`DRAFT_Q_ALPHA`] 同批定谳。
pub const DRAFT_Q_FLOOR: f32 = 0.0;

/// **是否启用 host 侧草稿 q**（true = 真机 A/B 高 ~8% AL）。
///
/// 2026-11-17：`[spec] q_host` 键退休；生产固定 true。
pub const DRAFT_Q_HOST: bool = true;

/// boot 旋钮(显式依赖律,2026-10-10:环境变量是隐式依赖,引擎内部
/// **零 env 读取** —— env 派生数据由入口(server config)/ 测试用例经
/// 本结构显式传入;[`EngineKnobs::from_config`] 是唯一的入口侧构造器,
/// [`Default`] = 生产基线)。
#[derive(Clone, Debug)]
pub struct EngineKnobs {
    /// **装载旋钮**(`[load]` 段;从配置文件来,不读 env —— 用户裁决 2026-10-19)
    pub load: owl_shared::config::LoadCfg,
    /// **rope 外推/缩放**(`[model.rope]`;GGUF 档生效;缺省关)
    pub rope: owl_shared::config::RopeCfg,
    /// **视觉塔**(`[vision] enabled`):装载 `model.visual.*` + 允许 VLM 请求。
    /// 缺省 false = 纯文本路径逐字节不变(27B 视觉档显式开)。
    pub vision: bool,
    /// **视觉塔按 grid 捕获 CUDA 图**（`[vision] graph`；缺省 true）。
    /// 只对复制档塔 + 小网格（≤1024 patch）生效；失败自动回落 eager。
    pub vision_graph: bool,
    /// **视觉塔线性层 GEMM 档**（`[vision] gemm`；缺省 f16）。
    /// int8 = CUTLASS + 评估期量化（只对复制档塔生效；需 `cutlass-i8`）。
    pub vision_gemm: owl_shared::config::VisionGemm,
    /// **GGUF 视觉塔单文件**(`[vision] path`;None = 同目录唯一候选)。
    /// 仅 GGUF 档 + `vision = true` 消费。
    pub mmproj: Option<std::path::PathBuf>,
    /// lm_head 量化方案(`[model].head_quant`;boot 投影到 tag filter)
    pub head_quant: owl_shared::config::HeadQuant,
    /// 稠密主干量化（由 `[model] quant` 派生；boot 投影到 tag filter）
    pub dense_quant: owl_shared::config::DenseQuant,
    /// tag 过滤通配符(`[dispatch] tag_wildcard`;诊断 `*`)
    pub tag_wildcard: bool,
    /// 步级探针(诊断面;Default = 全关)
    pub probes: crate::engine::StepProbes,
    /// **测试专用**块池容量覆写(None = 生产自动:按剩余显存取满;
    /// 原 `[store].pool_tokens` 配置项已于 2026-10-22 删除)。
    pub pool_tokens: Option<usize>,
    /// 草稿域(深度/哑草稿/家族目录/池量化/verify 诊断)
    pub draft: DraftCfg,
    /// 前缀缓存(缺省开;原 OWL_PREFIX_CACHE≠"0")
    pub prefix_cache: bool,
    /// **整枝塌缩**(`[kvmem].bulk_drop_when_tier_full`;缺省 false = 保守)。
    pub bulk_drop_when_tier_full: bool,
    /// **前缀无感删除(图像段)**(`[vision] image_evict`;缺省关)。
    ///
    /// 开 = 客户端给图像打可删标记时:页对齐 pad + 删除后**保留位置洞、
    /// 不转 K、不移动幸存 token 的 position**,新 token 从 `max_pos+1` 追加;
    /// 不重算删点之后的 token,可无限次丢弃旧图片缓存。依赖 `prefix_cache` + 分页池(f16 或 fp8-e4m3) + 视觉档(boot 门;任缺 = 拒启)。
    pub image_evict: bool,
    /// **思考档默认值**（`chat_template.toml` 的 `reasoning_effort`；**缺省**语义）。
    ///
    /// 只作用于引擎**自己渲染协议**的路径（单轮原始 prompt：`ChatOpts` 由引擎填）。
    /// 多轮 chat 面由服务端先渲染模板、请求里的 `reasoning_effort` 覆盖本值 ——
    /// 「配置 = default，运行时以用户为准」的那一侧在服务面，不在这里。
    /// `None` = 不注入（Qwen4 协议档按 `High`，与历史行为一致）。
    pub reasoning_effort: Option<owl_models::protocol::ReasoningEffort>,
    /// **图片 leave-gap 的位置空洞预留**（token 数；`[runtime] gap_reserve_factor`）。
    /// rope 表按 `max_context_length + 本值` 建；多出来的位置只允许 gap 会话消费。
    pub gap_reserve: usize,
    /// **页对齐 pad 词**(`[vision] image_evict_pad`;缺省 `。`;空串 = 自动)。
    /// 模型敏感项:27B 实测 `\n` 会让回答开头吐 `<`;`。` 干净。必须恰 1 token。
    pub image_evict_pad: String,
    /// **宿主层预算 MiB**(状态存储三层的中层;缺省 **0 = 关层**,REQ C4)。
    /// 环境变量 `OWL_HOST_CACHE_MB`;S3-3b(回灌)接线前开了也没用
    pub ram_pool_size: usize,
    /// **选择层索引采集(B 轴 B-0;缺省关)**。`OWL_INDEX_PROBE=1` / `[kvmem].index`。
    ///
    /// 开则:块边界(与 GDN 快照同处)采集 Mean-K 并登记进 store 的索引账
    /// (`AssetKind::Index`,host 层)。缺省走 GPU 块级归约(`index_gpu=true`)，
    /// 只回读索引；旧 host 整页回读路径保留作 golden/排障。
    /// `select_decode` 蕴含它(打分的前置件)。
    pub index_probe: bool,
    /// **索引采集设备化**(缺省 true):GPU 块级 Mean-K，只回读索引；
    /// false = 旧 host 整页回读路径（golden/排障）。`[kvmem].index_gpu`。
    pub index_gpu: bool,
    /// **选择层覆盖率探针 —— 诊断面**(缺省关)。`OWL_COVERAGE_PROBE=1`。
    ///
    /// 开则额外做**真重诊断**:K/V 全量回读 + host 逐元素解码 +
    /// `true_block_mass`(逐 query 行 × (层,头) 扫**全 ctx** 的因果 softmax) + 论文口径保真对照 + 方案 A/B 对照 + 覆盖率曲线/上界报告。
    /// 单边界的成本**含 `ctx` 因子** ⇒ 全军一遍是 **O(ctx²)**
    /// (27B/8k 实测单次 6.3s = 墙钟 32%)⇒ **只在末个边界跑一次**
    /// (`OWL_COV_ANALYZE_EVERY` 可改)。诊断档另有一个副作用:
    /// prefill 桶图**让位 eager**(与 `pf_bisect` 同律,响亮告知一次)。
    ///
    /// 🔴 **测性能不要把生产面跟它一起开** —— 它会把整跑拖成诊断账
    /// (生产面只需 `select_decode`)。
    pub coverage_probe: bool,
    /// **选择层接进 decode —— 生产总开关**(缺省关)。`OWL_SELECT_DECODE=1` / `[kvmem].select_decode`。
    ///
    /// 开则:召回点之后的本 turn decode 步,注意力只读**视图页表**
    /// (选中块 ++ 新生成尾部;方案 A = 原位置,**不做 re-RoPE**),
    /// `sel_pt`/`sel_len` 两个图输入槽每步写;召回点之前/无视图 ⇒ 写全量链
    /// (与不开时逐字等价)。
    /// **前置**:图档(视图走输入槽)+ `index_probe` + 宿主层(超卖档)。
    /// 不依赖 `coverage_probe` —— 那是诊断面。
    /// XQA 裸 decode 臂与视图**不共戴**(页表语义两套)⇒ 当前需 `decode_xqa=0`。
    pub select_decode: bool,
    /// **B-3e-2:部分宿主驻留**(缺省关)。`OWL_SELECT_PARTIAL=1` / `[kvmem].select_partial`。
    ///
    /// 开则:每个召回点把**被踢出工作集**的链块 `decref` + 逐块下沉到宿主
    /// (会话表写占位),并把选中的宿主块回灌回来;prefill 的"过去"改走
    /// **子集页链**(否则会读到占位符)。前提:`select_decode` + 宿主层(`OWL_HOST_CACHE_MB` / `OWL_SNAP_HOST_MB`)。
    /// 这正是**低显存档位**(池 < ctx)成立的那一件 —— 不开它,
    /// 链无法超出池容量。
    pub select_partial: bool,
    /// **prefill 窗口(仅前缀命中的追加 turn)**;0 = 关。
    /// 过去视图 = sink + 最近 window,attention ∝ window;冷 prefill 不裁。
    pub prefill_window_tokens: usize,
    /// 窗口前的 sink token 数(系统提示 / tools schema)。
    pub prefill_window_sink_tokens: usize,
    /// **prefill 过去视图口径**(`[kvmem].prefill_view`;缺省 `OnHole` = 旧行为)。
    ///
    /// `Always` = prefill 与 decode 同源稀疏视图 ⇒ attention ∝ 工作集
    /// (单 3090 / 27B / w4a8 / 64k 实测 prefill 1791→1994 t/s,+10.5%)。
    /// **语义变更**(过去只读选中块),默认不开 —— 质量门未立。
    pub prefill_view: owl_shared::config::PrefillViewMode,
    /// **prefill 召回点的选块口径**(`[kvmem].prefill_select`;缺省 `Topk` = 旧行为)。
    ///
    /// `Recency` = 参照实现 `repos/ninfer-kvmem-actkv` 的 prefill 口径
    /// (`pick_prefill_ungrouped`:sink + 从最新往前填满 ⇒ 可见面 = 头 + **连续**
    /// 近期窗)。受控对照用:scattered top-k 窗口是否让模型 OOD。
    pub prefill_select: owl_shared::config::PrefillSelectMode,
    /// **驱逐策略**(B-4;缺省 `lru`)。`OWL_EVICT_POLICY=lrfu[:λ]`。
    ///
    /// - `lru` = 现役基线(`last_use` 升序);
    /// - `lrfu` = **attention-aware LRFU**:召回点选中的块 keep-score 抬升
    ///   (`KS ← λ·KS + (1−λ)·hit`)⇒ 出序时"又冷又没被注意力用过"的先下沉。
    ///   我们只**下沉**不丢内容 ⇒ 该策略决定的是"谁的设备副本先让位"。
    pub evict_policy: owl_store::EvictPolicyKind,
    /// **分析边界目标 ctx**(诊断;0 = 最后一个边界)。`[kvmem].analyze_at_ctx`。
    pub coverage_analyze_at: usize,
    /// **方案对照档**(`OWL_SCHEME_PROBE`;诊断):多读一份 V + host 算 A/B/dense。
    /// 入口面一次性解析(引擎内部零 env 读取)。
    pub coverage_scheme_probe: bool,
    /// 方案对照的最小 ctx(`OWL_SCHEME_MIN_CTX`;0 = 每个边界都算)
    pub coverage_scheme_min_ctx: usize,
    /// **重诊断步进**(`OWL_COV_ANALYZE_EVERY`;None = 每边界都诊断)
    pub coverage_analyze_every: Option<usize>,
    /// **每 turn 工作集的对外事实(配置面)** —— `[kvmem].workspace_per_req`(token;
    /// 含 sink/recent 保底)。装配期由 [`derive_turn_ws`] 派生下面三件:
    /// `select_blocks`(召回预算块数)/ `dense_floor`(准入地板字节)/ 池下限里的每 turn 页数。
    /// **零 env 覆盖**(配置是唯一来源,见 §8.27)。
    pub workspace_per_req: usize,
    /// **verify 视图带宽上限**(token;0 = 跟随 `workspace_per_req`)。
    /// 只裁剪 verify 的 KV 视图;decode 视图仍用完整工作集。
    pub verify_view_tokens: usize,
    /// **GQA 聚合 = max**(`[kvmem].gqa_aggregation`;上游默认)。
    /// false = mean(组内查询头先取均)。
    pub gqa_max: bool,
    /// **最终 query replay**(`[kvmem].query_replay`;KVMem §5.2)。
    pub query_replay: bool,
    /// **召回预算**(块数)= `ceil(workspace_per_req/page) − sink − recent`。
    /// **派生量**(唯一产地 = [`derive_turn_ws`],装配期写;测试档可直接构)。
    /// 视图 = 保底 + 按分 top-k ⇒ 这是"选择层丢多少"的内部旋钮。
    pub select_blocks: usize,
    /// 保底 sink / recent(块;缺省 2 / 4)
    pub select_sink: usize,
    pub select_recent: usize,
    /// **保底 sink / recent 的 token 口径**(`[kvmem].select_*_tokens`;0 = 用块数)。
    /// boot 期按页宽换成块数写入 `select_sink`/`select_recent`(单源 = 块口径)。
    pub select_sink_tokens: usize,
    pub select_recent_tokens: usize,
    /// **召回打分 scorer**(`[kvmem].score_mode`;缺省 cosine-max = 历史行为)。
    pub score_mode: owl_shared::config::ScoreModeCfg,
    /// **query 窗 token 数**(`[kvmem].select_query_tokens`;缺省 64)。
    pub select_query_tokens: usize,
    /// **一跳邻接传播强度 α**(`[kvmem].select_graph_alpha`;缺省 0 = 关)。
    pub select_graph_alpha: f32,
    /// **时间序分层抽样块数**(`[kvmem].select_stratified`;缺省 0 = 关)。
    /// 与 sink/recent 同级**先占预算**,余下才给 top-k —— 保证"全文每段都有眼睛"。
    pub select_stratified: usize,
    /// **召回节奏**(块边界):每 k 个边界做一次**完整召回**(打分+按分选择),
    /// 其余边界**只采索引、不干预驻留**。缺省 **1 = 每个边界都完整召回**
    /// (旧行为,逐位不变)。`OWL_RECALL_EVERY` / `[kvmem].recall_every`。
    ///
    /// 为什么要有这一档:单次打分是 O(块数) **线性**,但"每块边界都打"⇒ 一次
    /// prefill 累计 **O(块数²)** —— 262k 下 ≈57s(release)/边界数 2048。
    /// 参考实现把这条曲线压回线性,靠的是**每请求只召回一次**。
    ///
    /// 廉价档的语义 = **两次完整召回之间不改变选择**(驻留交给 A 轴,
    /// 下一次完整召回时一次性对齐)⇒ 搬运量由"选择变了多少"决定,
    /// 而不是由"过了多少个边界"决定。
    /// ⚠️ 第一版曾让廉价档走"近期选择 + 调和",**实测净亏**:
    /// 两份名单互相覆盖 ⇒ 调和 +92% / 下沉回灌翻倍 / 末边界覆盖率读数失真。
    /// **末个边界永远是完整召回**(decode 消费的视图取自它)。
    pub recall_every: usize,
    /// **虚拟化是否开着**(`[kvmem] select_decode && select_partial`;boot 搬运,
    /// 唯一产地 = `KvmemCfg::virtualization_enabled`)。
    /// 用途:**所有解锁类护栏的判据** —— 非 Strict 地板、池小于上下文,
    /// 都只在这条为真时放行。
    pub kvmem_virtualization: bool,
    /// **准入地板的事实(配置面)** = `[kvmem].dense_floor_mib`(MiB;`None` = 未给)。
    /// 装配期按**池页宽**换成页数(`ceil(MiB/page_bytes)`,页数 0 保留 0)。
    /// `None` = 跟随虚拟化姿态:开 ⇒ 页数 = 工作集页数;关 ⇒ `Strict`。
    /// **配置只存 MiB 事实,页数在装配期落**(A7:地板与池下限同一把尺)。
    pub dense_floor_mib: Option<u64>,
    /// **磁盘总池预算 MiB**(S6;0 = 关层)。宿主两级都满时的最后一站
    /// (**内容不丢**)；KV 与快照共享这一层。
    pub disk_pool_size: usize,
    /// **磁盘内容目录**(空 = 关层)。
    pub disk_pool_dir: String,
    /// **主动 checkpoint 的内部节奏**（不是配置键）：磁盘层启用后自动运行。
    /// `step_bytes = 0` 仅供测试关路径；生产缺省见
    /// [`CheckpointPolicy::default`]。
    pub checkpoint_policy: crate::engine::CheckpointPolicy,
    /// **准入满员姿态**(S3b;缺省响亮拒)。`OWL_ADMIT_ON_FULL=reject|queue[:ms]`。
    ///
    /// `Reject` = 准入拒(客户端该降并发/重试,不是压缩上下文);
    /// `Queue { max_wait_ms }` = 留队首等下一次事件重判(超时则拒)。
    pub admission_on_full: owl_store::QueuePolicy,
    /// **首 token 超期动作**(`[runtime] ttft_on_expire`)：
    /// `Ignore` 静默继续（缺省）/ `Warn` 警告一次继续 / `Stop` 警告并强停。
    pub ttft_on_expire: owl_shared::config::TtftOnExpire,
    /// **per-turn 直接显存地板的缺省值**(S3b;设计卷 §2.4;**页口径**)。
    ///
    /// 装配期由 [`Self::derive_turn_ws`] 落值(`dense_floor_mib` 事实 × 池页宽)。
    /// `Strict` = 全量 dense 驻留(非虚拟化档的唯一诚实值);
    /// 请求可用 `TurnOpts::dense_floor` 逐 turn 覆写 —— 覆写面当前只认 `Strict`
    /// (**响亮拒**,见 `running::submit_session_opts`:接受非 Strict 而无执行面
    /// 就是静默降级)。
    pub dense_floor: owl_store::TurnFloor,
    /// eager 直发,跳过图捕获(原 OWL_NO_GRAPH;**总闸**)
    pub no_graph: bool,
    // **`prefill_tail_merge` 字段已删**（2026-11-16 用户裁决）：合并由
    // prefill 的激活工作区预算决定（引擎的账）。当前定值 = [`PREFILL_TAIL_MERGE`]。
    // **`slice_every` / `slice_tokens` 字段已删**（2026-11-16 用户裁决 B）：
    // 相位节奏 = 内核常数 `sched_policy::SLICE_EVERY`（为什么要切片由引擎
    // 自己知道：有人在 decode + 有人欠 prefill）。
    /// **本档配置的最大输出长度**（`[runtime] max_generation_length`；2026-11-16 用户裁决）。
    ///
    /// 准入预算 = 本请求上下文 + **本次请求的 max_tokens**（先被本 cap 与
    /// 上下文窗口夹过）—— 一轮在 submit 时就把它预留住，在跑的 turn 不会被
    /// 新人挤占。2026-11-17 裁决 A：cap 只夹单请求上限，不再整体预留。
    pub max_generation_length: usize,
    // **腾挪/压力 8 个字段已删**（2026-11-16 用户裁决）：策略在
    // `owl_store::PressurePolicy`（零旋钮），引擎不再需要把它们从配置搬进来。
    /// **末段页对齐已恒开**（2026-11-16 用户裁决：删键，默认开）：块边界
    /// 快照只在页对齐处拍；单块档不切一刀就一个快照都没有 ⇒ 下一轮全量重算。
    // **`prefill_align_tail` 字段已删**（原 `[store] prefill_align_tail`）。
    // **`snap_decode_stride` 字段已删**（2026-11-17）：拍摄节流收为
    // [`DECODE_SNAP_STRIDE`]，不再走配置。
    /// **prefill-only FP8→F16 影子**(`[kernel] prefill_shadow`;2026-10-31 复辟)。
    /// 装配期由 `kernel_cfg::apply` → 族 `configure` 投递给核侧。
    pub prefill_shadow: bool,
    /// **FI plan 图档瓦**(`[dispatch] fi_cuda_graph`;2026-10-18 图档单图立案):
    /// 开 ⇒ 形状对 ctx 全域恒定(可烘图的先决条件)。装配期由
    /// `kernel_cfg::apply` → 族 `configure` 投递(env 与原子一次落)。
    pub fi_cuda_graph: bool,
    /// **decode 单图烘 plan 上界**(`[dispatch] fi_plan_bake`;None = 现状 piecewise)
    pub fi_plan_bake: Option<usize>,
    /// **图自携 FI plan restore**(`[dispatch] fi_plan_restore`;缺省 true):
    /// true = 捕获窗内把本 plan 表烘成图内 memcpy(桶图旧行为);
    /// false = 图不烘表 ⇒ **host 是唯一权威**,每个图回放前窗外发虚拟算子
    /// `flashinfer_fi_plan_sync`
    /// (decode/verify 既有;prefill 桶已退役,2026-10-21)。
    pub fi_plan_restore: bool,
    /// TS 探针槽(原 OWL_TS_PROBE)
    pub ts_probe: bool,
    /// GDN 槽数覆写(缺省 8;原 OWL_MAX_ACTIVE_TURNS)
    pub gdn_slots: usize,
    /// **跨会话合批上限**(B5.1;缺省 1 = 串行,逐字节现状)。
    /// >1 = 调度面拼 T=N 裸 decode(M1;spec off / 单卡 / 无选择层)。
    pub max_batch: usize,
    /// **GDN 快照设备槽数**(缺省 4;原 OWL_SNAP_MAX)。
    /// 注意:历史注释曾写成 "spec 快照轮回滚缓冲",那是旧义;现在
    /// `memory.rs` 用它算 `gdn_snap = gdn_row × snap_device_slots`,与 spec 无关。
    pub snap_device_slots: usize,
    /// 消息边界快照**恒开**（2026-11-16 键退休）：门 = 消费者存在
    /// （`prefix_cache && snap_device_slots>0`）+ 分隔串可解析；否则自动回退粗锚点。
    /// **可删图前锚点快照恒开**（2026-11-16 键退休）：截图在 prompt 尾部时，
    /// 预填充末快照的键落在被删页上 ⇒ 删除发生时幸存页没有边界快照，只能
    /// 退回 fresh。锚点 = **每张可删图段起点**（同游程也各拍）；预填充必须在
    /// 这些边界**强制切块**才能拍出 GDN 态（见 `prefill_step_chunk_msg` 的
    /// `hard_snaps`）。旧图的锚点键是内容身份，前缀命中时不会重拍。
    /// 门 = **消费者存在**（`image_evict && prefix_cache && snap_device_slots>0`）。
    /// 消息开启标记文本覆盖(空 = 模型 `ChatFormat.im_open`)
    pub snap_msg_delim: String,
    /// **每会话持久快照上限**（Tail + History；`[store.gdn].snap_session_cap`；必须 >= 1）
    pub snap_session_cap: usize,
    /// **单会话 GPU 驻留快照上限**（`[store.gdn].snap_session_device_cap`；0 = 不额外限制）
    pub snap_session_device_cap: usize,
    /// **尾部连续保留张数**（`[store.gdn].snap_tail_keep`）
    pub snap_tail_keep: usize,
    /// **基础快照密度**（页；`[store.gdn].snap_density_pages`；0 = 关密度）
    pub snap_density_pages: usize,
    /// **分叉边界钉成锚点**（`[store.gdn].snap_pin_fork`）
    pub snap_pin_fork: bool,
    /// **显存治理占比**(`[store].vram_budget`;缺省 0.97;0 = 治理禁用)
    pub vram_budget: f64,
    /// **单值总预留 MiB**(缺省 714;含图执行/warmup/碎片)。
    /// prefill 瞬态不在这里:由 `prefill_chunk` 代码派生。
    pub vram_activation_reserve: u64,
    /// **账本闭合绊线 MiB**（`[store] vram_offbook_bound_mb`；boot 闭合审计用）
    pub vram_offbook_bound_mb: u64,
    /// 裸续写输出,绕过 chat 模板(原 OWL_RAW_COMPLETION)
    pub raw_completion: bool,
    /// **逐步 logits top-K 落盘路径**(`[probes] logit_dump`;空 = 关)。
    /// 放 knobs 而不是 `StepProbes`:后者是 `Copy` 纯开关盒,String 进去就破
    /// (`spec_rt.q_dump` 同律)。
    pub logit_dump: String,
    /// 采样开关(缺省开;OWL_SAMPLER=greedy → false)
    pub sampler_enabled: bool,
    /// 采样参数(temp/topk/topp/rep;缺省 = 反循环服务档)
    pub sampler: crate::sampling::SamplerCfg,
    /// 设备诊断/调优选项(srv_timing/cap_prof/launch_sync/free_legacy/
    /// graph_flags/capture_slab_mb;原散点 OWL_* 直读 →
    /// owl_cuda::DiagOpts 一体携带,入口经 DiagOpts::from_config 填充)
    pub cuda: owl_cuda::DiagOpts,
    /// 解释器执行环境(硬件档/KV 策略/量化/分派旋钮;Default = 生产基线)
    pub env: owl_models::env::EnvProvider,
}

impl Default for EngineKnobs {
    fn default() -> Self {
        Self {
            load: owl_shared::config::LoadCfg::default(),
            rope: owl_shared::config::RopeCfg::default(),
            vision: false,
            vision_graph: true,
            vision_gemm: owl_shared::config::VisionGemm::F16,
            mmproj: None,
            head_quant: owl_shared::config::HeadQuant::Off,
            dense_quant: owl_shared::config::DenseQuant::F16,
            tag_wildcard: false,
            probes: crate::engine::StepProbes::default(),
            pool_tokens: None,
            draft: DraftCfg::default(),
            prefix_cache: true,
            bulk_drop_when_tier_full: false,
            image_evict: false,
            reasoning_effort: None,
            gap_reserve: 0,
            image_evict_pad: "。".to_string(),
            ram_pool_size: 0,
            disk_pool_size: 0,
            checkpoint_policy: crate::engine::CheckpointPolicy::default(),
            disk_pool_dir: String::new(),
            index_probe: false,
            index_gpu: true,
            coverage_probe: false,
            coverage_analyze_at: 0,
            coverage_scheme_probe: false,
            coverage_scheme_min_ctx: 0,
            coverage_analyze_every: None,
            select_decode: false,
            select_partial: false,
            prefill_window_tokens: 0,
            prefill_window_sink_tokens: 8192,
            prefill_view: owl_shared::config::PrefillViewMode::default(),
            prefill_select: owl_shared::config::PrefillSelectMode::default(),
            evict_policy: owl_store::EvictPolicyKind::Lru,
            workspace_per_req: 2240,
            verify_view_tokens: 0,
            gqa_max: true,
            query_replay: false,
            select_blocks: 64,
            select_sink: 2,
            select_recent: 4,
            select_stratified: 0,
            select_query_tokens: 64,
            select_graph_alpha: 0.0,
            score_mode: owl_shared::config::ScoreModeCfg::default(),
            select_sink_tokens: 0,
            select_recent_tokens: 0,
            recall_every: 1,
            kvmem_virtualization: false,
            dense_floor_mib: None,
            admission_on_full: owl_store::QueuePolicy::Reject,
            ttft_on_expire: owl_shared::config::TtftOnExpire::default(),
            dense_floor: owl_store::TurnFloor::Strict,
            no_graph: false,
            max_generation_length: 32768,
            prefill_shadow: false,
            fi_cuda_graph: false,
            fi_plan_bake: None,
            fi_plan_restore: true,
            ts_probe: false,
            gdn_slots: 8,
            max_batch: 1,
            snap_device_slots: 4,
            snap_msg_delim: String::new(),
            snap_session_cap: 30,
            snap_session_device_cap: 0,
            snap_tail_keep: 12,
            snap_density_pages: 128,
            snap_pin_fork: true,
            vram_budget: 0.97,
            vram_activation_reserve: 714,
            vram_offbook_bound_mb: 1536,
            raw_completion: false,
            logit_dump: String::new(),
            sampler_enabled: true,
            sampler: crate::sampling::SamplerCfg::default(),
            cuda: owl_cuda::DiagOpts::default(),
            env: owl_models::env::EnvProvider::default(),
        }
    }
}

impl EngineKnobs {
    /// **驱逐策略映射**(单源):`[kvmem].evict_policy` → store 词汇。
    /// (分层:shared 不依赖 store ⇒ 映射在本层;与地板映射同律。)
    fn evict_policy_of(cfg: &owl_shared::config::KvmemCfg) -> owl_store::EvictPolicyKind {
        match cfg.evict_policy {
            owl_shared::config::EvictPolicyCfg::Lru => owl_store::EvictPolicyKind::Lru,
            owl_shared::config::EvictPolicyCfg::Lrfu { lambda } => {
                owl_store::EvictPolicyKind::Lrfu(lambda as f64)
            }
        }
    }

    /// **准入地板映射**(单源):配置三态 → `TurnFloor`(装配期定谳)。
    /// 配置层只存事实(`virtualization_enabled` + `dense_floor_mib`),
    /// 到 store 词汇的映射在本层(分层:shared 不得依赖 store)。
    ///
    /// ⚠️ 这里只能给**页几何未知时的占位**:
    /// - 非虚拟化 ⇒ `Strict`(唯一诚实值,不会变);
    /// - 虚拟化 ⇒ `Pages(0)`,真值由 [`Self::derive_turn_ws`] 在池页宽已知后落
    ///   (显式 MiB → 页 / 未给 ⇒ 工作集页数)。
    fn dense_floor_of(cfg: &owl_shared::config::KvmemCfg) -> owl_store::TurnFloor {
        Self::dense_floor_for(cfg.virtualization_enabled(), cfg.dense_floor_mib)
    }

    /// 地板映射的**唯一实现**(按两份事实入参;探针/测试档直接构 knobs 时
    /// 也走这一条 —— 不得在别处再写一次“虚拟化开 ⇒ Pages(0)”:那样两处
    /// 迟早对不上)。
    ///
    /// `floor_mib = Some(n)` 时仍需页宽才能定页数 ⇒ 本函数给的是
    /// `Pages(0)` 占位,**真值在装配期**(见 [`Self::dense_floor_with_mib`])。
    pub fn dense_floor_for(virtualization: bool, floor_mib: Option<u64>) -> owl_store::TurnFloor {
        if !virtualization {
            // 虚拟化不在场 ⇒ 唯一诚实值(非 Strict 会被 boot 拦)
            return owl_store::TurnFloor::Strict;
        }
        // 页宽未知:先落 0 页占位(装配期 `derive_turn_ws` 用池页宽覆盖)。
        let _ = floor_mib;
        owl_store::TurnFloor::Pages(0)
    }

    /// **MiB 事实 → 页数地板**(唯一换算;页宽已知时用)。
    ///
    /// 向上取整到整页(少一页 = “承诺了又给不够”);`0 MiB` ⇒ `0 页`
    /// (= 允许全量下沉)。
    pub fn dense_floor_with_mib(mib: u64, page_bytes: usize) -> owl_store::TurnFloor {
        let page_bytes = page_bytes.max(1);
        let bytes = (mib as usize).saturating_mul(1 << 20);
        owl_store::TurnFloor::Pages(bytes.div_ceil(page_bytes))
    }

    /// **索引采集节奏（chunk 数）**：索引 D2H 批不能跟 `recall_every` 一样大 ——
    /// 暂存块在调和时受保护，r16 会把 256 块钉在池里（90K 实测池耗尽）。
    /// 上限 4 个 chunk（27B：64 页 = 2 MiB 索引输出），既散开同步点，
    /// 又保证 `workspace + 64 页` 装得进 2676 页池。
    pub(crate) fn index_cadence(&self) -> usize {
        const INDEX_BATCH_CHUNKS_MAX: usize = 4;
        self.recall_every.clamp(1, INDEX_BATCH_CHUNKS_MAX)
    }

    /// **每 turn 工作集的派生(唯一产地)** —— 对外一个 token 数,内部三件:
    /// 工作集页数 / 召回预算(块)/ 准入地板(**页数**,A7 起)。
    ///
    /// 为什么必须单点(2026-10-19):这三件在旧实现里**各算一次**
    /// (池下限算式算一遍页数、准入地板又算一遍、召回预算再写死一个块数)
    /// —— 迟早对不上;更糟的是**对外口径**只能靠人脑在"块/字节/token"之间换算。
    /// 现在配置只给 `workspace_per_req`(token),三件都从它派生,
    /// 且 boot 打 `[turn-ws]` 自证行(含池下限算式)。
    ///
    /// 语义:工作集 = **常驻块数**(含保底)= `sink + recent + 按分 top-k`。
    /// `top_k = 0`("只留保底")合法;`工作集 < 保底` = 配置不自洽 ⇒ **响亮拒**。
    /// ⚠️ `select_blocks` 是**总选中数**(`owl_store::select` 的预算就是总数,保底从
    /// 里面优先占),所以它 = `ws_pages`,**不是** `ws_pages − keep`(2026-10-19 踩过)。
    pub(crate) fn derive_turn_ws(
        workspace_tokens: usize,
        page_tokens: usize,
        page_bytes: usize,
        knobs: &mut EngineKnobs,
    ) -> Result<(usize, usize)> {
        let page = page_tokens.max(1);
        let ws_pages = workspace_tokens.div_ceil(page).max(1);
        if knobs.verify_view_tokens > workspace_tokens {
            return Err(owl_iface::contract::ModelError::Msg(format!(
                "boot: verify_view_tokens={} > workspace_per_req={} —— verify 只能裁剪、不能放大 decode 视图",
                knobs.verify_view_tokens, workspace_tokens
            )));
        }
        // **token 口径的保底**(参照实现 `resolve_kvmem_keep_allocation`):boot 期
        // 按页宽换成块数 —— 之后全仓只认块口径(单源)。`<= 0` 的 token 数 = 用块数。
        if knobs.select_sink_tokens > 0 {
            knobs.select_sink = knobs.select_sink_tokens.div_ceil(page);
        }
        if knobs.select_recent_tokens > 0 {
            knobs.select_recent = knobs.select_recent_tokens.div_ceil(page);
        }
        // 保底 = sink + recent + **分层抽样**(三者同级先占预算;分层为 0 时逐位回退)
        let keep = knobs.select_sink + knobs.select_recent + knobs.select_stratified;
        if ws_pages < keep {
            return Err(owl_iface::contract::ModelError::Msg(format!(
                "boot: 每 turn 工作集不自洽 —— workspace_per_req={} tok = {} 页 < 保底                  (sink {} + recent {} + 分层 {} = {} 页);要么调大工作集,要么调小保底",
                workspace_tokens,
                ws_pages,
                knobs.select_sink,
                knobs.select_recent,
                knobs.select_stratified,
                keep
            )));
        }
        // `select_blocks` = **总选中数(含保底)** —— 工作集页数就是它;保底是
        // 其中被优先占用的那部分(top-k = ws_pages − keep)。
        knobs.select_blocks = ws_pages;
        let ws_bytes = ws_pages * page_bytes.max(1);
        // 地板**只在虚拟化档**落:非虚拟化档的唯一诚实地板是 `Strict`
        // (boot 会拦非 Strict),别在这里越权改。
        //
        // A7(2026-10-19):地板是**页口径** —— 显式 MiB 按池页宽向上取整成页数;
        // 未给数则“地板 = 工作集页数”(与池下限/召回预算**同一套页数**,
        // 不再各处各算一遍字节)。
        if knobs.kvmem_virtualization {
            knobs.dense_floor = match knobs.dense_floor_mib {
                Some(mib) => Self::dense_floor_with_mib(mib, page_bytes),
                None => owl_store::TurnFloor::Pages(ws_pages),
            };
        }
        // **地板 ≤ 工作集 = 启动期约束**（2026-12-01 用户裁决）：
        // 容忍档地板超过工作集，视图永远保不住 ⇒ 配置自相矛盾。
        // 必须在 boot 响亮拒，不能拖到每个请求边界再 429。
        if let owl_store::TurnFloor::Pages(n) = knobs.dense_floor {
            if n > ws_pages {
                return Err(owl_iface::contract::ModelError::Msg(format!(
                    "boot: dense_floor={n} 页 > 工作集 {ws_pages} 页 ——                      地板/工作集配置自相矛盾；调大 [kvmem].workspace_per_req                      或调小 [kvmem].dense_floor_mib"
                )));
            }
        }
        Ok((ws_pages, ws_bytes))
    }

    /// 准入满员姿态的等待上限(毫秒;`Reject` ⇒ 0 = 不等)。
    /// **一次运行的条件摘要**(单行;boot 与探针都打)。
    ///
    /// 目的 = **让每个数字自带条件** —— 之前"左一个数字右一个数字对不上",
    /// 就是因为条件散在多个入口/env 里。本行是**关键子集**（池/层/KVMem/
    /// 图门），不是完整清单：`depth/max_batch/sampler/image_evict` 等仍有
    /// 独立日志行；改摘要时别把它当成"唯一事实源"。
    pub fn digest(&self) -> String {
        let q = match self.env.kv.quant {
            owl_models::env::KvQuant::None => "f16",
            owl_models::env::KvQuant::Fp8E4M3 => "fp8",
            // 主干新增变体(暂无核臂,选了会响亮拒);digest 只做标注
            owl_models::env::KvQuant::Fp8E5M2 => "fp8e5m2",
            owl_models::env::KvQuant::Int8 => "int8",
        };
        let ev = match self.evict_policy {
            owl_store::EvictPolicyKind::Lru => "lru".to_string(),
            owl_store::EvictPolicyKind::Lrfu(l) => format!("lrfu:{l}"),
        };
        // 地板一列打**事实**(配置面口径),不打占位页数(A7):
        // 页数要在池页宽已知的装配期才定 ⇒ 真值在 `[turn-ws]` 自证行。
        let fl = if !self.kvmem_virtualization {
            "Strict".to_string()
        } else {
            match self.dense_floor_mib {
                Some(mib) => format!("{mib}MiB→页"),
                None => format!("ws({}tok)→页", self.workspace_per_req),
            }
        };
        format!(
            "pool={:?} turns={} snap_device_slots={} ttft={:?} host={}M disk={}M dir={:?} prefix_cache={} align_tail={} bnd_stride={} | kvmem={}[idx={} gpu={} cov={} view={} part={} ws={}tok(sink{}+recent{}+topk{}@{}tok/page) every={} evict={} floor={}] | fi={} gdn_chunked={} kv={} graph_off={}",
            self.pool_tokens,
            self.gdn_slots,
            self.snap_device_slots,
            self.ttft_on_expire,
            self.ram_pool_size,
            self.disk_pool_size,
            self.disk_pool_dir,
            self.prefix_cache as u8,
            1, // prefill 末段页对齐（恒开；2026-11-16 键退休）
            DECODE_SNAP_STRIDE,
            if self.kvmem_virtualization {
                "ON"
            } else {
                "off"
            },
            self.index_probe as u8,
            self.index_gpu as u8,
            self.coverage_probe as u8,
            self.select_decode as u8,
            self.select_partial as u8,
            self.workspace_per_req,
            self.select_sink,
            self.select_recent,
            self.select_blocks,
            self.env.kv.page.max(1),
            self.recall_every,
            ev,
            fl,
            self.env.attn.fi as u8,
            self.env.gdn.chunked as u8,
            q,
            self.no_graph as u8,
        )
    }

    pub fn admission_max_wait_ms(&self) -> u64 {
        match self.admission_on_full {
            owl_store::QueuePolicy::Reject => 0,
            owl_store::QueuePolicy::Queue { max_wait_ms } => max_wait_ms,
        }
    }

    /// **入口侧组装器**(server config / 测试用例专用):自全量配置对象
    /// [`owl_shared::config::OwlConfig`] 显式组装,引擎内部零 env 读取。
    /// env → OwlConfig 的映射统一在 config loader(总账唯一登记点);
    /// 本函数只做 module → 旋钮的字段搬运。
    pub fn from_config(cfg: &owl_shared::config::OwlConfig) -> Result<Self> {
        // **准入姿态 = 配置单源**（F-02/F-03）：`[runtime] admission_on_full`，
        // 解析失败在构造期响亮拒（旧实现读 `OWL_ADMIT_ON_FULL` 并在坏值时
        // `process::exit(2)`）。
        let admission_on_full = match cfg.runtime.parse_admission_on_full() {
            Ok(owl_shared::config::AdmissionOnFullCfg::Reject) => owl_store::QueuePolicy::Reject,
            Ok(owl_shared::config::AdmissionOnFullCfg::Queue { max_wait_ms }) => {
                owl_store::QueuePolicy::Queue { max_wait_ms }
            }
            Err(e) => return Err(owl_iface::contract::ModelError::Msg(e)),
        };
        Ok(Self {
            load: cfg.load.clone(),
            rope: cfg.model.rope.clone(),
            vision: cfg.vision.enabled,
            vision_graph: cfg.vision.graph,
            vision_gemm: cfg.vision.gemm,
            mmproj: cfg
                .vision
                .path
                .clone()
                .filter(|p| !p.as_os_str().is_empty()),
            head_quant: cfg.model.head_quant,
            dense_quant: owl_shared::config::dense_quant_of(cfg.model.quant, cfg.model.format),
            tag_wildcard: cfg.kernel.tag_wildcard,
            probes: crate::engine::StepProbes::from_config(cfg),
            // ── **配置是唯一来源**(2026-10-19 统一)──
            // 本函数只做 `OwlConfig` → 旋钮的字段搬运,**不读任何 env**
            // (探针档/生产档走同一条路 ⇒ 同一份配置 = 同一套条件)。
            // 测试面只保留"运行器级"env(选卡/资产路径/场景过滤),见
            // `docs/arch/配置面-单一来源.md`。
            // 生产 = 自动(剩余显存);仅测试通过 `EngineKnobs` 直接覆写。
            pool_tokens: None,
            draft: DraftCfg {
                depth: cfg.spec.depth,
                family: cfg.spec.draft,
                dumb: cfg.spec.dumb,
                // 空串 = 未设(TOML 里写 `draft_path = ""` 的语义)
                dflash2_dir: cfg
                    .spec
                    .draft_path
                    .as_ref()
                    .filter(|p| !p.as_os_str().is_empty())
                    .map(|p| p.display().to_string()),
                mtp_dir: cfg.model.mtp_dir.as_ref().map(std::path::PathBuf::from),
                kv_quant: match cfg.store.kv.draft_kv_dtype {
                    owl_shared::config::DraftKvDtype::Fp8 => owl_models::env::KvQuant::Fp8E4M3,
                    owl_shared::config::DraftKvDtype::Bf16 => owl_models::env::KvQuant::None,
                },
                draft_window: cfg.spec.draft_window,
                draft_ring_output_reserve: cfg.spec.draft_ring_output_reserve,
                mtp_window: cfg.spec.mtp_window,
                mtp_sink: cfg.spec.mtp_sink,
                mtp_window_min_ctx: cfg.spec.mtp_window_min_ctx,
                mtp_ring: cfg.spec.mtp_ring,
                mtp_chain_reuse: cfg.spec.mtp_chain_reuse,
                mtp_draft_vocab: cfg.spec.mtp_draft_vocab,
                mtp_head_rows: cfg.spec.mtp_head_rows,
                mtp_dense_quant: cfg.spec.mtp_dense_quant,
                adaptive_depth: cfg.spec.adaptive_depth,
                depth_min: cfg.spec.depth_min,
                depth_max: cfg.spec.depth_max,
                depth_switch_ctx: cfg.spec.depth_switch_ctx,
                adaptive_min_tpr: cfg.spec.adaptive_min_tpr,
                lookup: cfg.spec.lookup,
                lookup_skip_propose: cfg.spec.lookup_skip_propose,
                dflash_walk: cfg.probes.dflash_walk,
                q_alpha: DRAFT_Q_ALPHA,
                q_floor: DRAFT_Q_FLOOR,
                q_host: DRAFT_Q_HOST,
                q_dump: cfg.probes.q_dump.clone(),
                lookup_nmin: cfg.spec.lookup_nmin,
                lookup_nmax: cfg.spec.lookup_nmax,
                lookup_nstrong: cfg.spec.lookup_nstrong,
                lookup_agree: cfg.spec.lookup_agree,
                lookup_widen_min: cfg.spec.lookup_widen_min,
                tp_draft: cfg.spec.tp_draft,
            },
            prefix_cache: cfg.store.prefix_cache,
            bulk_drop_when_tier_full: cfg.kvmem.bulk_drop_when_tier_full,
            image_evict: cfg.vision.image_evict,
            // 模板变量住在服务面的 `chat_template.toml`（2026-11-16 裁决：
            // 模板变量不属于引擎配置）⇒ 本字段由 **server 组装层**回填；
            // `from_config` 只给缺省（None = 不注入，行为同历史）。
            reasoning_effort: None,
            gap_reserve: cfg.runtime.gap_reserve_tokens(),
            image_evict_pad: cfg.vision.image_evict_pad.clone(),
            // 宿主总池（KV 与快照共享；2026-11-18 用户裁决）
            ram_pool_size: cfg.store.ram_pool_size,
            disk_pool_size: cfg.store.disk_pool_size,
            checkpoint_policy: crate::engine::CheckpointPolicy::default(),
            disk_pool_dir: cfg.store.disk_pool_dir.clone(),
            // ── KVMem 选择层(B 轴):全部来自 `[kvmem]`,零 env ──
            // 生产面(`select_decode`/`select_partial`/索引/预算/节奏)与
            // 诊断面(`coverage_probe`)是**两扇门**:低显存档只开前者。
            // ⚠️ `index` **蕴含于 `select_decode`**(打分的前置件;少了它
            // 选择层无从算分)—— 这条只是在旋钮上取并,不是第二个配置项。
            index_probe: cfg.kvmem.index || cfg.kvmem.select_decode,
            index_gpu: cfg.kvmem.index_gpu,
            coverage_probe: cfg.kvmem.coverage_probe,
            coverage_analyze_at: cfg.kvmem.analyze_at_ctx,
            // 诊断面也一律配置单源（F-03）：`[kvmem] coverage_*`。
            coverage_scheme_probe: cfg.kvmem.coverage_scheme_probe,
            coverage_scheme_min_ctx: cfg.kvmem.coverage_scheme_min_ctx,
            coverage_analyze_every: (cfg.kvmem.coverage_analyze_every > 0)
                .then_some(cfg.kvmem.coverage_analyze_every),
            select_decode: cfg.kvmem.select_decode,
            select_partial: cfg.kvmem.select_partial,
            prefill_window_tokens: cfg.kvmem.prefill_window_tokens,
            prefill_window_sink_tokens: cfg.kvmem.prefill_window_sink_tokens,
            prefill_view: cfg.kvmem.prefill_view,
            prefill_select: cfg.kvmem.prefill_select,
            evict_policy: Self::evict_policy_of(&cfg.kvmem),
            workspace_per_req: cfg.kvmem.workspace_per_req,
            verify_view_tokens: cfg.kvmem.verify_view_tokens,
            gqa_max: matches!(
                cfg.kvmem.gqa_aggregation,
                owl_shared::config::GqaAggregationCfg::Max
            ),
            query_replay: cfg.kvmem.query_replay,
            // `select_blocks` = 派生量(装配期 `derive_turn_ws` 按池页宽写);
            // 此处保留构造器缺省,测试档可直接覆盖。
            select_blocks: 64,
            select_sink: cfg.kvmem.select_sink,
            select_recent: cfg.kvmem.select_recent,
            select_stratified: cfg.kvmem.select_stratified,
            select_query_tokens: cfg.kvmem.select_query_tokens.max(1),
            score_mode: cfg.kvmem.score_mode,
            select_graph_alpha: cfg.kvmem.select_graph_alpha as f32,
            select_sink_tokens: cfg.kvmem.select_sink_tokens,
            select_recent_tokens: cfg.kvmem.select_recent_tokens,
            recall_every: cfg.kvmem.recall_every,
            kvmem_virtualization: cfg.kvmem.virtualization_enabled(),
            // 地板 = **事实**(MiB 配置项);页数在装配期按池页宽落(`derive_turn_ws`)。
            dense_floor_mib: cfg.kvmem.dense_floor_mib,
            // 准入姿态(S3b):`[runtime] admission_on_full`;缺省响亮拒。
            admission_on_full,
            ttft_on_expire: cfg.runtime.ttft_on_expire,
            // per-turn 地板缺省。三态(2026-10-19 配置化;A7 改页口径):
            // - 虚拟化未开 ⇒ **Strict**(全量 dense;唯一诚实值)
            // - 虚拟化开 + `[kvmem].dense_floor_mib = N` ⇒ `Pages(ceil(N·MiB / 页字节))`
            // - 虚拟化开 + 未给数 ⇒ `Pages(工作集页数)` = "只要自己那套装得下就准入"
            //   (搬运与腾位交给 A/B 两轴;这是低显存档的默认姿态)
            // 两个虚拟化分支的真值都由 `derive_turn_ws`(页宽已知)落 —— 这里
            // 只放 `dense_floor_of` 的三态占位。
            dense_floor: Self::dense_floor_of(&cfg.kvmem),
            no_graph: !cfg.cuda.graph,
            prefill_shadow: cfg.kernel.prefill_shadow,
            fi_cuda_graph: cfg.kernel.fi_cuda_graph,
            // 哨兵:0 = 取 max_context_length(FI 调度表的图档上界 = 单序列 ctx 的天然上界;
            // 这样档位改 max_context_length 时上界跟着走,不必两处手改)
            fi_plan_bake: cfg
                .kernel
                .fi_plan
                .bakes()
                .then_some(cfg.runtime.max_context_length),
            fi_plan_restore: !cfg.kernel.fi_plan.bakes(),
            ts_probe: cfg.kernel.ts_probe,
            // 配置单源（2026-11-05 F-03）：不再读 `OWL_MAX_ACTIVE_TURNS` /
            // `OWL_GDN_SLOTS`；旧 env 残留由 config-ux 迁移清单收尾。
            gdn_slots: cfg.store.gdn.gdn_slots,
            // 合批上限:配置文件单源(`[runtime] max_batch`;env 不参与 ——
            // 用户裁决 2026-10-19:引擎行为参数只许配置文件显式声明)
            max_batch: cfg.runtime.max_batch,
            max_generation_length: cfg.runtime.max_generation_length,
            // 快照池容量 = 配置单源（F-03；不再读 `OWL_SNAP_MAX`）
            snap_device_slots: cfg.store.gdn.snap_device_slots,
            snap_msg_delim: cfg.store.gdn.snap_msg_delim.clone(),
            snap_session_cap: cfg.store.gdn.snap_session_cap,
            snap_session_device_cap: cfg.store.gdn.snap_session_device_cap,
            snap_tail_keep: cfg.store.gdn.snap_tail_keep,
            snap_density_pages: cfg.store.gdn.snap_density_pages,
            snap_pin_fork: cfg.store.gdn.snap_pin_fork,
            vram_budget: cfg.store.vram_budget,
            vram_activation_reserve: cfg.store.vram_activation_reserve,
            vram_offbook_bound_mb: cfg.store.vram_offbook_bound_mb,
            raw_completion: cfg.probes.raw_completion,
            logit_dump: cfg.probes.logit_dump.clone(),
            sampler_enabled: cfg.sampling.mode == owl_shared::config::SamplerMode::Sampling,
            sampler: crate::sampling::SamplerCfg::from_sampling(&cfg.sampling),
            cuda: owl_cuda::DiagOpts::from_config(cfg),
            env: owl_models::env::EnvProvider::from_config(cfg),
        })
    }
}

/// 草稿域配置(spec 草稿器;深度/家族目录/池量化/verify 诊断 ——
/// 原 knobs 顶层六散字段收编;量化用 KvQuant 枚举,bool 和稀泥废除)
#[derive(Clone, Debug)]
pub struct DraftCfg {
    /// 投机深度(0 = off;结构上限 7)
    pub depth: usize,
    /// 草稿族(auto/mtp/dflash2;显式选择见 `SpecDraft`)
    pub family: owl_shared::config::SpecDraft,
    /// 哑草稿诊断面(无草稿器时)
    pub dumb: bool,
    /// DFlash2 草稿检查点目录(⚠️ W4A16 量化家族 syvai 系)
    pub dflash2_dir: Option<String>,
    /// MTP 头覆盖路径(目录或 `.gguf`;None = 检查点自带)
    pub mtp_dir: Option<std::path::PathBuf>,
    /// 草稿池 KV 存储(None = f16;Fp8E4M3 = 偷显存档;真源 = `[store.kv] draft_kv_dtype`)
    pub kv_quant: owl_models::env::KvQuant,
    /// DFlash2 草稿环窗口(0 = auto = 检查点 sliding_window)
    pub draft_window: usize,
    /// DFlash2 草稿环的一轮输出预留(token;0 = 不预留)
    pub draft_ring_output_reserve: usize,
    /// MTP 草稿注意力滑动窗口(tok;0 = 关;仅 MTP)
    pub mtp_window: usize,
    /// MTP 草稿注意力 sink(tok;最老前缀;仅 window>0 生效)
    pub mtp_sink: usize,
    /// 窗口生效的最小绝对 ctx(tok;0 = 不设额外门槛)
    pub mtp_window_min_ctx: usize,
    /// MTP 草稿 KV 物理环(T5;仅 MTP + window>0)
    pub mtp_ring: bool,
    /// 草稿链内容寻址复用（`[spec] mtp_chain_reuse`；false = 每会话重建整条链）
    pub mtp_chain_reuse: bool,
    /// **GGUF MTP 草稿的头子集档**(`[spec] mtp_draft_vocab`;只服务 Qwen4 内建 MTP)
    pub mtp_draft_vocab: owl_shared::config::MtpDraftVocab,
    /// **草稿打分头的前缀行数上限**(`[spec] mtp_head_rows`;0 = 全表;
    /// 只接 int8-row 头 ⇒ 每步少读 ~440 MB)
    pub mtp_head_rows: usize,
    /// **MTP 稠密件的装载期量化档**(`[spec] mtp_dense_quant`;f16 缺省)
    pub mtp_dense_quant: owl_shared::config::MtpDenseQuant,
    /// 自适应 depth（仅 MTP；两档图族 boot 期预捕获）
    pub adaptive_depth: bool,
    /// 自适应档下限 depth
    pub depth_min: usize,
    /// **长窗口上限 depth**（0 = 不变宽；见 `[spec] depth_max`）
    pub depth_max: usize,
    /// 切档 ctx 阈值（pos >= 阈值用下限）
    pub depth_switch_ctx: usize,
    /// T1b 滚动降档门（tokens/round）
    pub adaptive_min_tpr: f32,
    /// DFlash2 lookup-augmented drafting（LABD；仅 DFlash2）
    pub lookup: bool,
    /// 强后缀命中时跳过 DFlash2 收割面（二选一档；需 lookup）
    pub lookup_skip_propose: bool,
    /// DFlash2 选择器 walk 策略（`[probes] dflash_walk`；AL 消融量具）
    pub dflash_walk: owl_shared::config::DflashWalk,
    /// 草稿 q 的 logit 缩放（引擎常数 [`DRAFT_Q_ALPHA`]）
    pub q_alpha: f32,
    /// 草稿 q 的均匀地板（引擎常数 [`DRAFT_Q_FLOOR`]）
    pub q_floor: f32,
    /// 是否启用 host 侧草稿 q（引擎常数 [`DRAFT_Q_HOST`]）
    pub q_host: bool,
    /// 草稿 q 标定 dump 路径（`[probes] q_dump`；空 = 关）
    pub q_dump: String,
    pub lookup_nmin: usize,
    pub lookup_nmax: usize,
    pub lookup_nstrong: usize,
    pub lookup_agree: usize,
    /// 拉宽门槛（0 = 需 match_len >= depth_max；>0 = 降到该值）——窗宽控制器的主旋钮
    pub lookup_widen_min: usize,
    /// verify taps 退回 last_hidden(排查开关)
    /// TAPDECL 二分臂(声明期 tapped 不挂输出槽)
    /// **TP 档放行投机**(`[spec] tp_draft`;缺省 false ⇒ `tp.rs` 的 v1 护栏仍拒)
    pub tp_draft: bool,
}

impl Default for DraftCfg {
    fn default() -> Self {
        Self {
            tp_draft: false,
            depth: 0,
            family: owl_shared::config::SpecDraft::Auto,
            dumb: false,
            dflash2_dir: None,
            mtp_dir: None,
            kv_quant: owl_models::env::KvQuant::None,
            draft_window: 0,
            draft_ring_output_reserve: 2048,
            mtp_window: 0,
            mtp_sink: 64,
            mtp_window_min_ctx: 0,
            mtp_ring: false,
            mtp_chain_reuse: true,
            mtp_draft_vocab: owl_shared::config::MtpDraftVocab::Auto,
            mtp_head_rows: 0,
            mtp_dense_quant: owl_shared::config::MtpDenseQuant::F16,
            adaptive_depth: false,
            depth_min: 3,
            depth_max: 0,
            depth_switch_ctx: 49152,
            adaptive_min_tpr: 3.0,
            lookup: false,
            lookup_skip_propose: false,
            dflash_walk: owl_shared::config::DflashWalk::Conditional,
            q_alpha: DRAFT_Q_ALPHA,
            q_floor: DRAFT_Q_FLOOR,
            q_host: DRAFT_Q_HOST,
            q_dump: String::new(),
            lookup_nmin: 6,
            lookup_nmax: 12,
            lookup_nstrong: 6,
            lookup_agree: 0,
            lookup_widen_min: 0,
        }
    }
}

/// 引擎构造参数(纯资源面 + boot 旋钮,零模型语义)
#[derive(Clone, Debug)]
pub struct EngineConfig {
    /// 设备序(GpuClient Ordinal;UUID 钉卡 A2.6 挂账)
    pub device_ordinal: usize,
    /// 单 turn token 预算 = KV 直排槽位(prompt + 生成 ≤ 此值)
    pub max_context_length_tokens: usize,
    /// prefill 块长(token/块;W1 块式喂入)。约束:块内 kv_len 峰值
    /// (块基址 + 块长)≤ OWL_MAX_KV=256(attention 窗寄存器上限);
    /// 默认 128。长 ctx 批核另案(§五.3)
    pub prefill_chunk: usize,
    /// boot 旋钮(显式依赖;入口/测试填充,Default = 生产基线)
    pub knobs: EngineKnobs,
}

pub struct EngineBuilder<D: DeviceClient> {
    /// 设备面(**唯一咽喉**:分配/归还/换层都在这里发事件;见 `iface::handle`)
    face: DeviceHandle<D>,
    /// **共享账本单元**(与执行态 store 的 `StoreCore` 同一本;boot 造、随句柄传)
    ledger: owl_store::SharedLedger,
    /// 本引擎句柄使用的**稳定** `LedgerCell`(TP rank1 预接管/幂等 adopt 的键;
    /// `ledger_entry` 每次调用会包新 Arc,不能拿它做同一性判断)
    ledger_cell: owl_iface::handle::LedgerCell,
    cfg: EngineConfig,
    /// boot 显存快照(准入预算装配的真源;S3b §23.3)
    boot: BootVram,
}

/// boot 显存快照(设计卷 §23.3 的实测口径;只读两份数字)
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct BootVram {
    /// 开卡后 `cuMemGetInfo` free(字节;CUDA ctx 已在 free 里扣掉 —— 不进底价)。
    /// 无设备账档(CPU mock)= 0。
    v_card_bytes: u64,
    /// 本卡 total(用于 `[vram-gov]` 与治理禁用判定;2026-10-24)
    total_bytes: u64,
    /// `EngineBuilder::new` 时刻的**本卡**引擎 live 账(权重 = 装载后 − 此值)。
    live_at_new: u64,
}

impl BootVram {
    /// 装载前 live 快照(TP 装配的 per-card 权重基线用)
    pub(crate) fn live_at_new(&self) -> u64 {
        self.live_at_new
    }
}

/// **boot 显存计划编译**(V0:结构 + 对账,不改分配行为)。
///
/// 所有固定项来自分配后的真实账(权重/GDN/快照/草稿)或显式基准预算
/// (图 slab 用 `planned_graph_slab_mb` 的开池预留);主 KV 池单列。
/// `MemoryPlan` 是后续 `BudgetInputs` 的唯一来源,不再用两次 `live_bytes()`
/// 的残差反推运行底价。
fn build_memory_plan(
    boot: &BootVram,
    cfg: &EngineConfig,
    pool: &StatePool,
    weights_bytes: u64,
    draft_weights_bytes: usize,
    graph_slab_bytes: usize,
    planned_slab_mb: u64,
) -> Result<owl_store::MemoryPlan> {
    let tier_budget = owl_store::tier_budget_of(cfg.knobs.ram_pool_size, cfg.knobs.disk_pool_size);
    let block_bytes = pool.block_bytes();
    let page = pool.geom.page.max(1);
    let mut fixed = pool.memory_components();
    // **P2-2**：图族已捕获，GraphSlab 用实测值回填；日志里的“开池预留”
    // 走 `planned_graph_slab_mb`（`GRAPH_SLAB_BUDGET` 只是捕获前占位）。
    let Some(graph_slab) = fixed
        .iter_mut()
        .find(|c| c.id == owl_store::ComponentId::GraphSlab)
    else {
        return Err(owl_iface::contract::ModelError::Msg(
            "MemoryPlan: memory_components 缺 GraphSlab 项".into(),
        ));
    };
    graph_slab.bytes = graph_slab_bytes;
    graph_slab.source = owl_store::PlanSource::Measured;
    owl_shared::log_info!(
        "boot",
        "MemoryPlan 图 slab: 实测 {:.1}MiB / 开池预留 {}MiB",
        graph_slab_bytes as f64 / 1048576.0,
        planned_slab_mb,
    );
    fixed.insert(
        0,
        owl_store::MemComponent::new(
            owl_store::ComponentId::Weights,
            weights_bytes as usize,
            owl_store::PlanSource::Measured,
            owl_store::Tier::Gpu,
            owl_store::Owner::System,
        ),
    );
    // 草稿权重是**目标权重之后**才装载的;旧 plan 只记了 target,导致
    // `/debug/vram.plan_audit` 长期缺 0.8G/rank。它是常驻权重,必须进
    // fixed,并且 `to_budget_inputs` 会把它与 target 合成 `weights_bytes`。
    if draft_weights_bytes > 0 {
        fixed.insert(
            1,
            owl_store::MemComponent::new(
                owl_store::ComponentId::DraftWeights,
                draft_weights_bytes,
                owl_store::PlanSource::Measured,
                owl_store::Tier::Gpu,
                owl_store::Owner::System,
            ),
        );
        owl_shared::log_info!(
            "boot",
            "MemoryPlan 权重: target {:.1}MiB + draft {:.1}MiB",
            weights_bytes as f64 / 1048576.0,
            draft_weights_bytes as f64 / 1048576.0,
        );
    }
    let plan = owl_store::MemoryPlan::new(
        0,
        owl_store::CardPlan {
            total_bytes: boot.total_bytes as usize,
            free_at_boot_bytes: boot.v_card_bytes as usize,
            reserve_bytes: (cfg.knobs.vram_activation_reserve << 20) as usize,
        },
        fixed,
        owl_store::PoolPlan {
            pages: pool.geom.nb,
            page_tokens: page,
            tokens: pool.geom.nb.saturating_mul(page),
            per_token_bytes: (block_bytes / page).max(1),
            block_bytes,
            bytes: pool.kv_pool_bytes(),
            gdn_slots: pool.geom.gdn_slots,
            gdn_row_bytes: pool.gdn_row_bytes(),
        },
        owl_store::TierPlan {
            host_bytes: tier_budget.host_bytes,
            disk_bytes: tier_budget.disk_bytes,
        },
        owl_store::PlanPolicy {
            fixed_pool: pool.kv_pool_bytes() > 0,
        },
    )?;
    let check = plan.check_card();
    if !plan.duplicate_components().is_empty() {
        owl_shared::log_warn!(
            "boot",
            "MemoryPlan 固定项重复: {:?}(报告面会重复计数)",
            plan.duplicate_components()
        );
    }
    if !check.fits() {
        owl_shared::log_warn!(
            "boot",
            "MemoryPlan 超卡面: fixed+pool+reserve={:.1}MiB / free {:.1}MiB / total {:.1}MiB \
             (超 free {:.1}MiB, 超 total {:.1}MiB)",
            check.total_bytes as f64 / 1048576.0,
            check.card_free_bytes as f64 / 1048576.0,
            check.card_total_bytes as f64 / 1048576.0,
            check.over_free_bytes as f64 / 1048576.0,
            check.over_total_bytes as f64 / 1048576.0,
        );
    }
    owl_shared::log_info!("boot", "MemoryPlan: {}", plan.summary());
    Ok(plan)
}

/// **准入预算装配**(plan 的投影;设计卷 §23.3 表)。
///
/// 纪律:能测的必须测;无设备账档(CPU mock)由**固定池档**放宽规则接管
/// (`kv_face_bytes > 0` ⇒ 准入走池墙,卡级三项可为 0 —— 但由
/// `VramBudget::card_measured()` 标出,不装成"测过了")。
fn assemble_budget(
    cfg: &EngineConfig,
    plan: &owl_store::MemoryPlan,
) -> Result<owl_store::BudgetInputs> {
    // 非 Strict 地板需要虚拟化两扇门 —— 已前移到 `boot_knobs_check`（F-07）
    check_dense_floor_gate(cfg)?;
    let inputs = plan.to_budget_inputs()?;
    let mb = |b: usize| b as f64 / 1048576.0;
    if plan.card.total_bytes > 0 && inputs.weights_bytes == 0 {
        // 有设备账却算出权重 0 = 测量病（不是"没权重"）。A5.1：没有数字的项
        // 不许进预算式 —— 旧行为只 WARN，预算会按 0 权重放宽（F-08）。
        return Err(owl_iface::contract::ModelError::Msg(
            "准入预算:权重字节实测为 0(引擎 live 账未动?装载路径绕过账本?)—— 拒绝启动".into(),
        ));
    }
    let snap_pool = plan
        .component(owl_store::ComponentId::GdnSnapshots)
        .map_or(0, |c| c.bytes)
        + plan
            .component(owl_store::ComponentId::SpecSnapshots)
            .map_or(0, |c| c.bytes)
        + plan
            .component(owl_store::ComponentId::ReplaySnapshots)
            .map_or(0, |c| c.bytes);
    owl_shared::log_info!(
        "boot",
        "准入预算:卡可用 {:.1}MiB · 权重 {:.1}MiB · 运行底价 {:.1}MiB · KV 池面 {:.1}MiB({} 槽 × {}B) · GDN 行 {:.2}MiB × {} · 快照池 {:.1}MiB · 草稿池 {:.1}MiB · host {:.1}MiB · 卡级实测={}",
        mb(inputs.v_card_bytes),
        mb(inputs.weights_bytes),
        mb(inputs.runtime_floor_bytes),
        mb(plan.pool.bytes),
        plan.pool.pages,
        plan.pool.block_bytes,
        plan.pool.gdn_row_bytes as f64 / 1048576.0,
        plan.pool.gdn_slots,
        mb(snap_pool),
        mb(inputs.draft_pool_bytes),
        mb(inputs.host_bytes),
        inputs.weights_bytes > 0 && inputs.runtime_floor_bytes > 0,
    );
    Ok(inputs)
}

/// boot 序号(metrics 打点命名空间;进程内自增,b1/b2…)
static BOOT_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// **boot 分相显存取证**(P5,2026-10-22):每个里程碑打一行 `[vram-phase]`。
///
/// 目的:把 `smi − store 账 − context` 的 ~0.9G 残差按阶段拆开
/// (模块首载 / 草稿装载 / 池 / 图捕获与上传)。`used` = total − free
/// (驱动口径,含所有库内部分配);`delta` = 与上一里程碑之差。
/// 取证行用 `eprintln!`(无 log feature 的构建也要可见,与 `[ctx-max]` 同律)。
pub(crate) struct VramPhase {
    last_used: Option<u64>,
}

impl VramPhase {
    pub(crate) fn new() -> Self {
        Self { last_used: None }
    }

    pub(crate) async fn mark<D: DeviceClient + 'static>(
        &mut self,
        face: &mut DeviceHandle<D>,
        tag: &str,
    ) {
        self.mark_info(tag, face.mem_info().await);
    }

    /// 已取得实况后的落账(避免调用点重复实现;`Err` 也如实打印)。
    pub(crate) fn mark_info(
        &mut self,
        tag: &str,
        info: std::result::Result<(u64, u64), owl_iface::contract::ModelError>,
    ) {
        match info {
            Ok((free, total)) => {
                let used = total.saturating_sub(free);
                let delta = self.last_used.map(|p| used as i64 - p as i64).unwrap_or(0);
                owl_shared::log_info!(
                    "vram-phase",
                    "{tag}: used={:.1}MiB free={:.1}MiB delta={:+.1}MiB live={:.1}MiB",
                    used as f64 / 1048576.0,
                    free as f64 / 1048576.0,
                    delta as f64 / 1048576.0,
                    owl_shared::vram::live_bytes() as f64 / 1048576.0,
                );
                self.last_used = Some(used);
            }
            Err(e) => owl_shared::log_info!("vram-phase", "{tag}: 查询失败({e})"),
        }
    }
}

impl<D: DeviceClient + 'static> EngineBuilder<D> {
    /// **设备显存实况**(只读;boot/诊断面):`(free, total)`。
    pub async fn mem_info(&mut self) -> Result<(u64, u64)> {
        self.face.mem_info().await
    }
}

impl EngineBuilder<GpuClient> {
    /// 常规构造:按 cfg 绑定 GPU(ordinal)
    pub fn new(cfg: EngineConfig) -> Result<Self> {
        let face = spawn_gpu_face(&cfg)?;
        Self::on(cfg, face)
    }

    /// **TP 共享账本构造**(2026-10-20):把"**本 rank 写哪本书、按哪个 rank 记账**"
    /// 在**任何设备动作之前**落定。
    ///
    /// 为什么必须是构造期(不是装配期):事件账的接管判据是 **boot 期(零事件)**
    /// (`DeviceHandle::adopt_ledger`)—— 而**装载即发事件**(0.8B 就有 312 条)
    /// ⇒ 想让两 rank 写同一本,合流只能发生在装载之前。
    ///
    /// `dev_rank` 同样不能晚设:事件按 rank 分组,池复用键带 rank(P0-1)⇒
    /// 漏设会把两 rank 的临时块混池(反例 = 跨卡发句柄)。
    ///
    /// 用法(TP2):rank0 用 [`Self::new`](自造账本) → `rank0.ledger_cell()`
    /// 交给 rank1 的本构造;两侧**然后**再各自 `loader().slice(..)` 装载。
    pub fn new_with_ledger(
        cfg: EngineConfig,
        ledger: owl_store::SharedLedger,
        dev_rank: u8,
    ) -> Result<Self> {
        let face = spawn_gpu_face(&cfg)?;
        let engine = Self::on_with_ledger(cfg, face, ledger)?;
        engine.device().set_dev_rank(dev_rank);
        Ok(engine)
    }
}

/// GPU face 绑定(两个构造入口共用;诊断下沉口在 boot 只组装一次)。
fn spawn_gpu_face(cfg: &EngineConfig) -> Result<GpuClient> {
    GpuClient::spawn_with(
        DeviceSelector::Ordinal(cfg.device_ordinal),
        cfg.knobs.cuda.clone(),
        cfg.knobs.probes.debug,
        owl_shared::log::sink(),
    )
    .map_err(|e| ModelError::Msg(format!("engine: gpu 绑定失败 {e:?}")))
}

impl<D: DeviceClient + 'static> EngineBuilder<D> {
    /// 注入 face(CPU 测试/自定义后端;唯一构造机制,`new` 是其 GPU 特化)。
    ///
    /// **账本在这里造**(boot 唯一入口):装载/捕获期的分配也要进账 ⇒
    /// 必须在**任何设备动作之前**拥有账本;窗口侧 store 的 `StoreCore::open` 拿的是
    /// 同一本(`into_running` 传入)。
    pub fn on(cfg: EngineConfig, face: D) -> Result<Self> {
        let ledger = owl_store::shared_ledger(owl_store::tier_budget_of(
            cfg.knobs.ram_pool_size,
            cfg.knobs.disk_pool_size,
        ));
        Self::on_with_ledger(cfg, face, ledger)
    }

    /// 注入 face + **指定账本**(TP:两 rank 必须写同一本;测试:预置账本读)。
    pub fn on_with_ledger(
        cfg: EngineConfig,
        face: D,
        ledger: owl_store::SharedLedger,
    ) -> Result<Self> {
        // boot 显存快照(准入预算的真源;S3b §23.3)—— 必须在任何池/权重之前取
        // 2026-10-24:改读**本设备** account(TP2 两 rank 不再互相覆盖)
        let vram: VramSnapshot = face.vram_snapshot();
        let boot = BootVram {
            v_card_bytes: vram.free,
            total_bytes: vram.total,
            live_at_new: vram.live,
        };
        let ledger_cell = owl_store::ledger_entry(&ledger);
        // 输出口注入(2026-10-21):`[device-handle]` 的告警/自愈面走统一日志门
        // (level + tag 白黑名单);iface 不依赖 owl-shared ⇒ 在这里显式给。
        let face =
            DeviceHandle::new(face, Some(ledger_cell.clone())).with_sink(owl_shared::log::sink());
        Ok(Self {
            face,
            ledger,
            ledger_cell,
            cfg,
            boot,
        })
    }

    /// **接管已包好的句柄**(TP:两 rank 共用一本账;句柄由 `into_parts` 交出)。
    pub(crate) fn from_handle(
        cfg: EngineConfig,
        face: DeviceHandle<D>,
        ledger: owl_store::SharedLedger,
        boot: BootVram,
    ) -> Result<Self> {
        let ledger_cell = face
            .ledger_cell()
            .unwrap_or_else(|| owl_store::ledger_entry(&ledger));
        Ok(Self {
            face,
            ledger,
            ledger_cell,
            cfg,
            boot,
        })
    }

    /// 本引擎的**账本单元**(TP 接管/诊断面)。
    pub fn ledger_cell(&self) -> owl_store::SharedLedger {
        self.ledger.clone()
    }

    /// 设备面(boot 期上下文设置/诊断面)。
    pub fn device(&self) -> &DeviceHandle<D> {
        &self.face
    }

    /// 模型加载器(借用引擎 face;装载即校验,错误在 load 边界落地)。
    /// 面类型 = 句柄(`DeviceHandle<D>`)—— 装载期的每一块都进事件账(Weight 类);
    /// `load` 旋钮来自配置(`[load]` 段;用户裁决 2026-10-19:不读 env)。
    pub fn loader(&mut self) -> ModelLoader<'_, DeviceHandle<D>> {
        // **位置容量**：可用上下文（token 预算）仍是 max_context_length；rope 表必须按
        // `max_context_length + gap 预留` 建 —— 预留只给 image leave-gap，正常会话到不了。
        owl_shared::log_info!(
            "boot",
            "rope 位置容量：max_context_length={} + gap 预留={} ⇒ 表长 ≥ {}（预留只给 image leave-gap）",
            self.cfg.max_context_length_tokens,
            self.cfg.knobs.gap_reserve,
            self.cfg
                .max_context_length_tokens
                .saturating_add(self.cfg.knobs.gap_reserve)
        );
        // **Qwen4 内建 MTP 头**（GGUF `blk.N.nextn.*`）：只在选了 mtp 族且
        // 有深度时建（建了不跑 = 白占 37 MB）。`auto` 也建 —— 它会在 spec
        // 裁决里落 Mtp（Qwen35 的 MTp 走外部 mtp_dir，不受影响）。
        let want_qwen4_mtp = self.cfg.knobs.draft.depth > 0
            && !matches!(
                self.cfg.knobs.draft.family,
                owl_shared::config::SpecDraft::Dflash2
            );
        // **MTP 稠密件的装载期量化**（`[spec] mtp_dense_quant`；缺省 f16 = 旧行为）。
        // 门在装载面（`formats::qwen4::load`）—— 那里同时知道 `ctx.mtp` 与 `ctx.shard`，
        // 能对"非 MTP 档 / 多卡"两种误配**响亮拒**（本函数返回 ModelLoader，不产 Result）。
        let mtp_dense_plan = match self.cfg.knobs.draft.mtp_dense_quant {
            owl_shared::config::MtpDenseQuant::F16 => owl_models::module::QuantPlan::F16,
            owl_shared::config::MtpDenseQuant::W4G32 => owl_models::module::QuantPlan::W4G32Derive,
        };
        ModelLoader::new(&mut self.face, self.cfg.knobs.load.clone())
            .mtp_override(self.cfg.knobs.draft.mtp_dir.clone())
            .mtp_dense_plan(mtp_dense_plan)
            .build_mtp(want_qwen4_mtp)
            .rope(
                self.cfg.knobs.rope.clone(),
                self.cfg.max_context_length_tokens,
            )
            .rope_pos_cap(
                self.cfg
                    .max_context_length_tokens
                    .saturating_add(self.cfg.knobs.gap_reserve),
            )
            .vision(self.cfg.knobs.vision)
            .vision_gemm(match self.cfg.knobs.vision_gemm {
                owl_shared::config::VisionGemm::F16 => owl_models::layers::vision::VisionGemm::F16,
                owl_shared::config::VisionGemm::Int8 => {
                    owl_models::layers::vision::VisionGemm::Int8
                }
                owl_shared::config::VisionGemm::Fp8 => owl_models::layers::vision::VisionGemm::Fp8,
            })
            .mmproj(self.cfg.knobs.mmproj.clone())
    }

    /// 模型交引擎:状态块/槽/Session 组建 + warmup —— 仍不跑任何 turn,
    /// 返回执行态引擎(请求入口)。
    // A3 同步隔离:引擎单线程模型(每卡一线程);Arc 仅作共享句柄,
    // 不跨线程发送 —— clippy 的 Send+Sync 建议不适用。
    #[allow(clippy::arc_with_non_send_sync)]
    pub async fn run(self, loaded: LoadedModel) -> Result<Engine<DeviceHandle<D>>> {
        let t_run = std::time::Instant::now();
        let EngineBuilder {
            face,
            ledger,
            ledger_cell: _,
            mut cfg,
            boot,
        } = self;
        let (rm, tokenizer) = loaded.into_parts();
        // MoE bank 事实要在 `rm` 被拆走之前取出来（`into_running` 用）。
        let moe_load = rm.moe.clone();
        // 池分配前的 live 快照 = 权重/杂项(不含池)。单卡直接当 per-card 基线;
        // weights = 装载增量。TP2 由 `TpEngine` 取两 rank 合计后摊分。
        // 2026-10-24:读本设备快照(per-device account)。
        let live_before_pool = face.vram_snapshot().live;
        let weights_bytes = live_before_pool.saturating_sub(boot.live_at_new);
        // 设备侧装配(单卡:tp = None;双 rank 走 `TpEngine` 的同一 `boot_rank`)
        let dev = boot_rank(
            face,
            &mut cfg,
            rm,
            Some(&tokenizer),
            None,
            live_before_pool,
            None,
            None,
            t_run,
            owl_models::layers::qwen4::StageRole::Whole,
            None,
        )
        .await?;
        let mut engine = into_running(
            cfg,
            tokenizer,
            boot,
            dev,
            None,
            ledger,
            weights_bytes,
            1,
            None,
            moe_load,
        )
        .await?;
        // **staging 预热放在就绪之前**(2026-10-27):把首次大下沉的
        // `cudaHostAlloc(≈600 ms)` 从 TTFT 关键路径搬到 boot。只在部分驻留档
        // 生效(其它档 = 后端 no-op)。
        // 失败 = 整机装配失败；已捕获的图族先显式关闭（F-05），不让 Drop 静默收。
        if let Err(e) = engine.prewarm_pinned_staging().await {
            engine.device.close_graphs_on_boot_failure().await;
            return Err(e);
        }
        Ok(engine)
    }

    /// 本引擎账本单元(TP2 rank1 **装载前**接管用;与 `TpEngine` 的合流同源)
    pub fn ledger_entry(&self) -> owl_iface::handle::LedgerCell {
        self.ledger_cell.clone()
    }

    /// **装载前接管账本**(TP2 rank1;2026-10-20):
    /// rank1 的模型/视觉塔装载事件必须直接进 rank0 的账本 —— 否则
    /// `TpEngine::assemble` 的 boot-only `adopt_ledger` 会拒(已发事件进孤儿账)。
    /// 幂等:同一本账重复接管 = Ok(`TpEngine` 后续再调一次)。
    pub fn adopt_ledger(&mut self, cell: owl_iface::handle::LedgerCell) -> Result<()> {
        self.face.adopt_ledger(cell)
    }

    /// **拆件**(TP 双 rank 装配面:face/cfg/账本同源单持有;S4 ⑤-K2)
    pub(crate) fn into_parts(
        self,
    ) -> (
        DeviceHandle<D>,
        EngineConfig,
        owl_store::SharedLedger,
        BootVram,
    ) {
        (self.face, self.cfg, self.ledger, self.boot)
    }

    /// 绑定设备序号(TP 探测面:UUID/BAR1/P2P 按 ordinal 查)
    pub(crate) fn device_ordinal(&self) -> usize {
        self.cfg.device_ordinal
    }

    /// **boot 显存快照**(TP 装配面:两 rank 共用 rank0 的实测底价)
    pub(crate) fn boot_vram(&self) -> BootVram {
        self.boot
    }
}

/// **按 store 名单删除 boot 淘汰文件**（engine 只做 I/O，不判断淘汰谁）。
fn remove_planned_files<'a, K, I>(entries: I, drop: &std::collections::BTreeSet<K>) -> usize
where
    K: Copy + Ord + 'a,
    I: IntoIterator<Item = (K, &'a std::path::Path)>,
{
    let mut removed = 0usize;
    for (key, path) in entries {
        if drop.contains(&key) && std::fs::remove_file(path).is_ok() {
            removed += 1;
        }
    }
    removed
}

/// **进执行态**(Engine 组装):host 侧账本单一,设备束 = rank0(+可选
/// peer rank1);单卡 `EngineBuilder::run` 与双 rank `TpEngine::run` 共用。
/// `stages` = **流水线段数**（1 = 单卡 / TP 双 rank 镜像；2 = layer split）。
///
/// 为什么由调用方传：`EngineConfig` 不带 `[parallel]`（卡位/模式在服务层解析），
/// 而 store 的块账必须知道“一条链跨几块设备池”（见 `BankPlan.stages`）。
#[allow(clippy::too_many_arguments)] // 显式参数按契约展开
pub(crate) async fn into_running<D: DeviceClient>(
    cfg: EngineConfig,
    tokenizer: owl_models::tokenizer::Tokenizer,
    boot: BootVram,
    mut dev: RankDev<D>,
    peer: Option<RankDev<D>>,
    ledger: owl_store::SharedLedger,
    weights_bytes: u64,
    stages: usize,
    // **段间 hand-off**（PP；`None` = 单卡/TP）。
    link: Option<crate::parallel::StageLink>,
    // **MoE bank 装载事实**（Some = 本档有 paged 专家；交给 store 登账）
    moe: Option<crate::loader::MoeLoad>,
) -> Result<Engine<D>> {
    // **store 装配(host 半;S3b §23.3)** —— 预算/策略/层布局/状态快照域:
    // 单卡与 TP 都**只做一份**(host 账单一)。
    let graph_slab_bytes = dev
        .graphs
        .slab_bytes()
        .max(peer.as_ref().map_or(0, |p| p.graphs.slab_bytes()));
    // 草稿权重实测:事件账里按唯一词表统计(两 rank 共享一本账 ⇒ 先合计再
    // 摊到每卡;与 `weights_bytes` 的 per-card 口径一致)。
    let rank_count = if peer.is_some() { 2usize } else { 1usize };
    let draft_weights_total =
        owl_store::book_lock(&ledger)?.open_bytes_by_prefixes(crate::DRAFT_WEIGHT_PREFIXES);
    let draft_weights_per_card = draft_weights_total / rank_count;
    let memory_plan = build_memory_plan(
        &boot,
        &cfg,
        &dev.pool,
        weights_bytes,
        draft_weights_per_card,
        graph_slab_bytes,
        planned_graph_slab_mb(&cfg, &dev.spec_rt),
    )?;
    // **装载后归还分配器缓存**（2026-12-14）：装载/捕获期会留下已 free 的缓存页
    // （`pool_cached` 实测 26~30 MiB）；它们不改变块账，但占着物理显存、直接压
    // ctx 上限。boot 收尾一次性 trim 掉，并把释放量如实打出来。
    {
        let t0 = std::time::Instant::now();
        match dev.graphs.session.face_mut().mem_pool_trim().await {
            Ok(freed) if freed > 0 => owl_shared::log_info!(
                "boot",
                "分配器缓存 trim: 归还 {:.1}MiB（{:.0}µs）",
                freed as f64 / 1048576.0,
                t0.elapsed().as_secs_f64() * 1e6
            ),
            Ok(_) => {}
            Err(e) => owl_shared::log_warn!("boot", "分配器 trim 失败（继续）: {e}"),
        }
    }
    // **账本闭合审计**（2026-12-14）：每次 boot 都做 —— 驱动"已用"对账
    // `Σ组件 + 池`。少算（新资源没登记）或多算（重复/估算过大）超界 ⇒ 拒启。
    // 这里是全机唯一一处"账 vs 物理"的收口：`MemoryPlan` 之后的任何新分配
    // 都逃不过它（要逃就必须改本函数，那是显式的）。
    {
        let bound_mb = cfg.knobs.vram_offbook_bound_mb.max(64);
        // **先把"谁占着"打出来，再判闭合**（2026-12-11）：闭合审计原本只报一个
        // 差额（少算 N MiB），要靠人猜；后端账本已按分配名聚合，这里直接上屏。
        // 顺序有意：**先报清单，再报差额** —— 差额超界时人第一眼看到的就是元凶。
        if let Some(rep) = dev.graphs.session.face_mut().alloc_census_report(16).await {
            owl_shared::log_info!("boot", "[vram-census] {rep}");
        }
        let (free_now, total_now) = dev.graphs.session.face_mut().mem_info().await?;
        let used_now = total_now.saturating_sub(free_now) as usize;
        // **三账同屏**（2026-12-11）：驱动已用 / 账本在册 / 计划账，三者对齐才谈得上
        // "谁没在账上"。账本在册从 census 报告里取（"在册 N 块 / 合计 X MiB"）。
        let ledger_mib = dev
            .graphs
            .session
            .face_mut()
            .alloc_census_report(1)
            .await
            .and_then(|r| ledger_total_mib(&r));
        owl_shared::log_info!(
            "boot",
            "[vram-3ledger] 驱动已用 {:.1}MiB ‖ 账本在册 {} ‖ 计划(fixed {:.1} + pool {:.1}) ‖ 账本外的驱动占用 {}",
            used_now as f64 / 1048576.0,
            ledger_mib
                .map(|v| format!("{v:.1}MiB"))
                .unwrap_or_else(|| "（后端无账本）".to_string()),
            memory_plan.fixed_bytes() as f64 / 1048576.0,
            memory_plan.pool.bytes as f64 / 1048576.0,
            ledger_mib
                .map(|v| format!("{:.1}MiB", used_now as f64 / 1048576.0 - v))
                .unwrap_or_else(|| "?".to_string()),
        );
        let closure = memory_plan.close(used_now, (bound_mb << 20) as usize)?;
        owl_shared::log_info!(
            "boot",
            "[vram-closure] 驱动已用 {:.1}MiB = 账上(fixed {:.1} + pool {:.1}) + 少算 {:.1} − 多算 {:.1}；界 {:.0}MiB；plan {:.1}（含 reserve {:.1}）",
            closure.driver_used_bytes as f64 / 1048576.0,
            closure.fixed_bytes as f64 / 1048576.0,
            closure.pool_bytes as f64 / 1048576.0,
            closure.unaccounted_bytes as f64 / 1048576.0,
            closure.overcount_bytes as f64 / 1048576.0,
            bound_mb as f64,
            closure.plan_bytes as f64 / 1048576.0,
            closure.reserve_bytes as f64 / 1048576.0,
        );
    }
    // **审计装配自检**（只在编了 `moe-audit` 时存在）：一条 boot 行同时回答
    // "审计有没有编进来" 与 "运行期开关是不是真的传到了引擎"。
    #[cfg(feature = "moe-audit")]
    owl_shared::log_info!(
        "boot",
        "[moe-audit] 编译=yes · 运行期开关 probes.moe_audit={}",
        cfg.knobs.probes.moe_audit
    );
    let budget_inputs = assemble_budget(&cfg, &memory_plan)?;
    let admission_policy =
        owl_store::AdmissionPolicy::new(cfg.knobs.gdn_slots.max(1), cfg.knobs.admission_on_full);
    let host_bytes = cfg.knobs.ram_pool_size << 20;
    // **S2:状态快照域三层化**(§25.2)—— 注册快照池布局(快照 = 「槽 × 片」),
    // 并把 store 的状态快照域宿主层挂上(KV 块账房宿主分片之外的部分)。
    // 放在 `Store::new` 之前:布局进 store 后 `StoreCore` 才知道快照的
    // 单条字节(宿主层的块粒度)。
    // **段事实**（2026-12-13 B1）：两段必须池几何一致（块号共享），
    // 每页字节各报一段；`block_bytes` 取 max（预算的保守口径）。
    let stages = stages.max(1);
    if stages > 1 {
        let Some(p) = peer.as_ref() else {
            return Err(ModelError::EngineInvariant {
                what: "into_running: stages=2 但 peer 缺席（流水线装配错）".into(),
            });
        };
        if p.pool.geom.nb != dev.pool.geom.nb || p.pool.geom.page != dev.pool.geom.page {
            return Err(ModelError::Msg(format!(
                "into_running: 两段池几何不一致（nb {}/{}，page {}/{}）—— \
                 块号共享要求两段 nb 先取 min 再分配",
                dev.pool.geom.nb, p.pool.geom.nb, dev.pool.geom.page, p.pool.geom.page
            )));
        }
    }
    let stage_block_bytes: Vec<usize> = if stages > 1 {
        vec![
            dev.pool.block_bytes(),
            peer.as_ref().map(|p| p.pool.block_bytes()).unwrap_or(0),
        ]
    } else {
        Vec::new()
    };
    // 块账的几何 = **主位（首段）的池**（store 只有一本KV 块账房；宿主/盘层 v1 关）。
    // 两段的每页字节**不同**（各自只含本段层），对账口径在 `stage_block_bytes`；
    // 取 max 会与 `assemble_budget`（按 dev 池推 per-token）矛盾 —— 实测 K=4
    // 不对称切分时 boot 拒启（19008 ≠ 2112），就是这里。
    let block_bytes = dev.pool.block_bytes();
    // **草稿侧 = 末段**（PP）：MTP 池/模式都在 stage1；单卡/TP = stage0。
    let spec_side = match (stages > 1, peer.as_ref()) {
        (true, Some(p)) => p,
        _ => &dev,
    };
    let mut bank = {
        let mut b = owl_store::Store::new(
            owl_store::BankPlan {
                nb: dev.pool.geom.nb,
                page: dev.pool.geom.page,
                block_bytes,
                mtp_block_bytes: spec_side.pool.mtp_block_bytes(),
                paged: dev.pool.geom.paged,
                prefix_cache: cfg.knobs.prefix_cache,
                mtp: spec_side.spec_rt.mode == SpecMode::Mtp,
                mtp_ring: spec_side.spec_rt.mtp_ring.is_some(),
                mtp_reuse: spec_side.spec_rt.mtp_chain_reuse,
                // 宿主层预算(REQ C4:默认关;0 = 关层)—— 与预算入参**同源**
                // (账域不得超总账;`StoreCore::open` 交叉校验)
                host_bytes,
                // **TP 宿主层平面数 = world**；流水线段的宿主层未接线 ⇒ 1
                // （`stages > 1 && world > 1` 由 store 的 `check_stage_accounting` 拒）。
                world: if stages == 1 && peer.is_some() { 2 } else { 1 },
                stages,
                stage_block_bytes,
            },
            budget_inputs,
            admission_policy,
            dev.pool.pool_layout(0),
            spec_side.pool.mtp_pool_layout(0),
            ledger,
        )?;
        // **MoE 专家账**（2026-12-11）：bank 是 loader 建的（只有它有源与槽），
        // 但"多少在显存 / 多少在 host / 下一步换谁"属于账房 —— 和 KV 池、快照池
        // 抢同一张卡，分开记就答不出"换进来还装得下吗"。策略在 `owl_store::moe`。
        if let Some(m) = moe.as_ref() {
            let c = b.moe_init(m.geom, &m.placement)?;
            // **开审计账**（`[probes] moe_audit`；只在编了 `moe-audit` 时存在）。
            // 不调用 ⇒ `moe_audit_report()` 恒 None ⇒ turn 末一行都不打（实测踩过）。
            #[cfg(feature = "moe-audit")]
            if cfg.knobs.probes.moe_audit {
                b.moe_audit_open(4096);
            }
            owl_shared::log_info!(
                "boot",
                "[moe-ledger] 层 {} × E{} / K{} · 单专家 {:.2}MiB ‖ 显存 {} 个 = {:.1}MiB · host {} 个 = {:.1}MiB · 槽 {}/{}",
                m.geom.layers,
                m.geom.experts,
                m.geom.slots,
                m.geom.expert_bytes as f64 / 1048576.0,
                c.device_experts,
                c.device_bytes as f64 / 1048576.0,
                c.host_experts,
                c.host_bytes as f64 / 1048576.0,
                c.slots_used,
                c.slots_total,
            );
            owl_shared::log_info!(
                "boot",
                "[moe-ledger] 实测 bank 字节：显存 {:.1}MiB / host {:.1}MiB（槽账按单专家均值折算 {:.1}/{:.1}MiB，差异=层间不等长与 MTP 层）",
                m.device_bytes as f64 / 1048576.0,
                m.host_bytes as f64 / 1048576.0,
                c.device_bytes as f64 / 1048576.0,
                c.host_bytes as f64 / 1048576.0,
            );
        }
        // **TP:peer 平面布局**(2026-10-20 双卡 KVMem)。两 rank 的池句柄 id
        // 是两套 ⇒ 每个平面必须用**自己那套** `PieceSpec` 组片(靠偏移平移不行)。
        // TP 的宿主层双平面；流水线段是**两本设备池**（不是平面），不走这里。
        if stages == 1 {
            if let Some(pr) = peer.as_ref() {
                b.attach_pool_peer(pr.pool.pool_layout(0))?;
            }
        }
        // **B-4 驱逐策略装配**(boot 一次;缺省 LRU ⇒ 与历史逐字一致)
        // 驱逐策略 + 整枝塌缩：配置交给 store，由 store 内部装配策略对象。
        b.configure_eviction(
            cfg.knobs.evict_policy.build(),
            cfg.knobs.bulk_drop_when_tier_full,
        );
        owl_shared::log_info!("store", "驱逐策略 = {}", b.eviction_policy_name());
        if cfg.knobs.index_probe {
            // B 轴索引几何:层 = 全注意力层数,头 = KV 头数,dim = head_dim
            b.attach_index(
                dev.pool.geom.dims.hd,
                dev.pool.kvs().len(),
                dev.pool.geom.dims.hkv,
            )?;
            owl_shared::log_info!(
                "boot",
                "选择层索引:采集开(dim={} 层={} KV 头={};每块 {}B)",
                dev.pool.geom.dims.hd,
                dev.pool.kvs().len(),
                dev.pool.geom.dims.hkv,
                b.index_block_bytes().unwrap_or(0)
            );
        }
        if dev.pool.geom.paged && dev.pool.snap_capacity() > 0 {
            // **TP**：两 rank 快照槽同形 ⇒ 挂 peer 布局（宿主层按 world 平面计）。
            // **PP**：两段的快照各含**本段层** ⇒ 一条快照 = 两段切片之和
            // （`attach_snap_layout_staged`）。capture/restore 用**同一个 slot 号**
            // 逐段执行 ⇒ 两段槽数必须同构，否则某一侧会静默丢快照 ⇒ boot 响亮拒。
            let epoch = if stages > 1 {
                let p = peer.as_ref().ok_or_else(|| ModelError::EngineInvariant {
                    what: "into_running: stages=2 但 peer 缺席（快照两段账）".into(),
                })?;
                if p.pool.snap_capacity() != dev.pool.snap_capacity() {
                    return Err(ModelError::Msg(format!(
                        "layer split: 两段快照槽数不等（首段 {} / 末段 {}）——                          段间 hand-off 用同一个槽号逐段拍/灌，槽数不等会静默丢一侧",
                        dev.pool.snap_capacity(),
                        p.pool.snap_capacity()
                    )));
                }
                b.attach_snap_layout_staged(dev.pool.snap_pool_layout(0), p.pool.snap_bytes())?
            } else {
                b.attach_snap_layout(dev.pool.snap_pool_layout(0))?
            };
            if stages == 1 {
                if let Some(pr) = peer.as_ref() {
                    b.attach_snap_layout_peer(pr.pool.snap_pool_layout(0))?;
                }
            }
            if let Some((own, far)) = b.snap_stage_bytes() {
                owl_shared::log_info!(
                    "boot",
                    "状态快照域三层化(Layer Split):快照 {} 槽 × (首段 {}B + 末段 {}B = {}B)/条\
                     (布局 epoch {epoch})· 共享宿主总池 {:.1}MiB",
                    dev.pool.snap_capacity(),
                    own,
                    far,
                    b.snap_bytes(),
                    b.snap_host_budget_bytes() as f64 / 1048576.0
                );
            } else {
                owl_shared::log_info!(
                    "boot",
                    "状态快照域三层化:快照 {} 槽 × {}B/条(布局 epoch {epoch})· 共享宿主总池 {:.1}MiB",
                    dev.pool.snap_capacity(),
                    dev.pool.snap_bytes(),
                    b.snap_host_budget_bytes() as f64 / 1048576.0
                );
            }
        }
        // **磁盘层接线 + 启动回加载**(S6;用户 2026-10-19):配置给配额与目录 ⇒
        // 接盘(**一层一个总池**：KV 与快照共享)+ **扫目录回填账**(内容惰性读:
        // 27B 一条快照 159 MiB,全量预读会把启动拖垮)。大小不符/超预算/重复 =
        // 隔离并逐条 WARN。
        //
        // 2026-11-18 用户裁决：删除 `snap_disk_mb`。盘层总池 = `disk_pool_size`，
        // 快照与 KV 竞争同一本盘账；不再预切分片，也不再因“snap_disk_mb=0”
        // 把快照盘层静默关掉。
        if cfg.knobs.disk_pool_size > 0 && !cfg.knobs.disk_pool_dir.is_empty() {
            let disk_total = cfg.knobs.disk_pool_size << 20;
            // **快照盘容量提示**(只报事实,不拒启):盘上一条快照 =
            // `snap_bytes × world`,TP2 就是两倍。总池装不下一条 = 快照永远
            // 落不了盘(仍可落宿主/设备)，必须响亮告知。
            if dev.pool.geom.paged && dev.pool.snap_capacity() > 0 {
                let per_file = dev.pool.snap_bytes().saturating_mul(b.world());
                let cap = dev.pool.snap_capacity();
                let fit = per_file.max(1);
                let n_fit = disk_total / fit;
                let need_mb = (per_file.saturating_mul(cap)).div_ceil(1 << 20);
                if per_file > 0 && n_fit == 0 {
                    owl_shared::log_warn!(
                        "store",
                        "磁盘总池 {} MiB 装不下**一条**快照:一条 = {}B(单 rank {} × world {})⇒ 至少要 {} MiB；                         快照只能落宿主/设备",
                        cfg.knobs.disk_pool_size,
                        per_file,
                        dev.pool.snap_bytes(),
                        b.world(),
                        need_mb.max(1)
                    );
                } else if n_fit < cap {
                    owl_shared::log_warn!(
                        "store",
                        "快照盘容量偏小:总池 {} MiB 只能装 {} 条(池容量 {} 条;一条 {} MiB = 单 rank {}B × world {})——                          到顶后新锚点逐条被隔离 ⇒ 跨重启召回面被裁。建议 disk_pool_size ≥ {}",
                        cfg.knobs.disk_pool_size,
                        n_fit,
                        cap,
                        per_file >> 20,
                        dev.pool.snap_bytes(),
                        b.world(),
                        need_mb.max(1)
                    );
                } else {
                    owl_shared::log_info!(
                        "store",
                        "快照盘容量:总池 {} MiB ⇒ 可容纳 {}/{} 条(一条 {} MiB = 单 rank {}B × world {})",
                        cfg.knobs.disk_pool_size,
                        n_fit,
                        cap,
                        per_file >> 20,
                        dev.pool.snap_bytes(),
                        b.world()
                    );
                }
            }
            // **INT8 V 布局版本隔离**(2026-11-04):V 从 packed dim-major
            // 改成 token-major 后,同一页的字节数不变但语义全变;磁盘 KV/
            // 快照文件名只按 token 链哈希,不携带布局版本。旧缓存若被新
            // 进程 adopt,会被当 token-major 读 ⇒ 静默错值。这里给 INT8
            // 单独一个子目录命名空间(旧目录原样保留,不删数据);切回
            // f16/fp8 时仍用原路径。
            let disk_root = if dev.pool.geom.is_int8() && !cfg.knobs.disk_pool_dir.is_empty() {
                format!("{}.int8-v2-token-major", cfg.knobs.disk_pool_dir)
            } else {
                cfg.knobs.disk_pool_dir.clone()
            };
            // **快照密度/锚点**在接盘前注入（布局规划器读它）。
            b.set_snap_plan_cfg(owl_store::SnapPlanCfg {
                density_pages: cfg.knobs.snap_density_pages,
                device_slots: cfg.knobs.snap_device_slots,
                tail_keep: cfg.knobs.snap_tail_keep,
                session_cap: cfg.knobs.snap_session_cap,
                pin_fork: cfg.knobs.snap_pin_fork,
            });
            let attach = &mut b.attach_disk(disk_root.clone())?;
            // **S6.1:按盘上链索引重建树**(跨重启复用的真身)。
            //
            // 顺序:①内容入账(`adopt_disk`)②索引解码(每条链 ≈32 KB,同步读一次)
            // ③`adopt_disk_chains` 逐链重算块身份 + 按"内容文件在场"截断到连续前缀
            // ④重建条目为**非设备层**(`slot = None`)⑤盘上没被任何重建链引用的
            // 内容 = 孤儿(占配额且永远用不上)⇒ 清掉(索引文件保留:只增不删)。
            let mut snap_entries =
                crate::mem::scan_dir_sync::<owl_store::SnapKey>(&attach.snap_root);
            let mut kv_entries =
                crate::mem::scan_dir_sync::<owl_store::ChainHash>(&attach.kv_root);
            // **盘配置缩小：先按淘汰序裁到当前预算，再 adopt**（2026-12-03）。
            //
            // 旧行为是“全量 adopt、超预算只告警”，缩盘后 used 会一直大于
            // budget，后续写盘永远借不到槽。这里在**内容入账之前**裁：
            //   ① 未被任何链索引引用的孤儿（最老优先）
            //   ② 从叶链尾向内**部分剔块**，遇到分叉点立即停手（单 child 前缀不算）
            //   ③ 剩余快照（最老优先）
            // **禁止整链删除**：树形前缀的根/分叉节点仍被新链引用，删掉会把
            // 新链一起截断。KV 删到分叉点仍不够时，启动响亮失败，
            // 不静默留一个永远写不进的盘池。
            let idx_files =
                crate::mem::scan_index_sync::<owl_store::ChainHash>(&attach.kv_root);
            // mtime 只作为 store 冷热排序的输入（越小越老）；engine 不解读。
            let stamp = |p: &std::path::Path| -> u64 {
                std::fs::metadata(p)
                    .and_then(|m| m.modified())
                    .ok()
                    .and_then(|t| t.duration_since(std::time::SystemTime::UNIX_EPOCH).ok())
                    .map(|d| d.as_nanos().min(u64::MAX as u128) as u64)
                    .unwrap_or(0)
            };
            let mut idxs = Vec::with_capacity(idx_files.len());
            let mut idx_stamps: Vec<u64> = Vec::with_capacity(idx_files.len());
            for (_, p) in &idx_files {
                let decoded = std::fs::read(p)
                    .map_err(|e| format!("{e}"))
                    .and_then(|bytes| {
                        owl_store::ChainIndex::decode(&bytes).map_err(|e| format!("{e}"))
                    });
                match decoded {
                    Ok(i) => {
                        idxs.push(i);
                        idx_stamps.push(stamp(p));
                    }
                    Err(e) => {
                        owl_shared::log_warn!("store", "链索引不可用 {}:{e}", p.display());
                    }
                }
            }
            let kv_residents: Vec<owl_store::DiskResident<owl_store::ChainHash>> = kv_entries
                .iter()
                .map(|(k, p, _)| owl_store::DiskResident {
                    key: *k,
                    stamp: stamp(p),
                })
                .collect();
            let snap_residents: Vec<owl_store::DiskResident<owl_store::SnapKey>> = snap_entries
                .iter()
                .map(|(k, p, _)| owl_store::DiskResident {
                    key: *k,
                    stamp: stamp(p),
                })
                .collect();

            // **策略全在 store**：孤儿 → 叶链尾部分删（遇到分叉停手）
            // → 剩余快照。engine 只拿 key 名单去删文件。
            let plan = b.plan_boot_disk_trim(&idxs, &idx_stamps, &kv_residents, &snap_residents)?;
            if !plan.drop_kv.is_empty() || !plan.drop_snap.is_empty() || plan.deficit_bytes > 0 {
                let removed_files = remove_planned_files(
                    kv_entries.iter().map(|(k, p, _)| (*k, p.as_path())),
                    &plan.drop_kv,
                ) + remove_planned_files(
                    snap_entries.iter().map(|(k, p, _)| (*k, p.as_path())),
                    &plan.drop_snap,
                );
                kv_entries.retain(|(k, _, _)| !plan.drop_kv.contains(k));
                snap_entries.retain(|(k, _, _)| !plan.drop_snap.contains(k));
                owl_shared::metrics::with_metrics_store(|m| {
                    m.counter_add(
                        "store.boot.trim_kv",
                        plan.drop_kv.len() as u64,
                        file!(),
                        line!(),
                    );
                    m.counter_add(
                        "store.boot.trim_snap",
                        plan.drop_snap.len() as u64,
                        file!(),
                        line!(),
                    );
                    m.counter_add(
                        "store.boot.trim_fork_stops",
                        plan.fork_stops as u64,
                        file!(),
                        line!(),
                    );
                });
                owl_shared::log_warn!(
                    "store",
                    "磁盘池缩小:预算 {} MiB / 实占 {} MiB ⇒ 丢弃 {} MiB（孤儿 + 链尾 {} KV + {} 快照，{} 处分叉停手，{} 文件；剩 {} MiB）",
                    plan.budget_bytes >> 20,
                    plan.total_bytes >> 20,
                    plan.total_bytes.saturating_sub(plan.remaining_bytes) >> 20,
                    plan.tail_kv_blocks,
                    plan.tail_snapshots,
                    plan.fork_stops,
                    removed_files,
                    plan.remaining_bytes >> 20
                );
                if plan.deficit_bytes > 0 {
                    // **磁盘是 cache，不是单请求的 KV 池**。所有叶支线都
                    // 停到分叉点后仍超预算，只说明缓存装不下，不允许因此
                    // 拒绝启动——单请求只要 KV 需求 ≤ 当前显存池就必须能跑。
                    // 超出的盘内容留到下一次写盘腾位时按 LRU/预算处理。
                    owl_shared::metrics::with_metrics_store(|m| {
                        m.counter_add("store.boot.disk_over_budget", 1, file!(), line!());
                    });
                    owl_shared::log_warn!(
                        "store",
                        "磁盘缓存仍超预算 {} MiB（{} > {}，缺 {} MiB；{} 处分叉停手，计划删 {} KV + {} 快照）⇒ 不阻塞启动：Disk 只是 cache，单请求资源看显存池；运行时写盘再按 LRU 腾位",
                        plan.deficit_bytes >> 20,
                        plan.remaining_bytes >> 20,
                        plan.budget_bytes >> 20,
                        plan.deficit_bytes >> 20,
                        plan.fork_stops,
                        plan.drop_kv.len(),
                        plan.drop_snap.len(),
                    );
                }
            }
            let (n_kv, n_snap) = (kv_entries.len(), snap_entries.len());
            let (ra, rb) = &mut b.adopt_disk_boot(kv_entries, snap_entries);
            owl_shared::log_debug!(
                "kv-move",
                "boot-adopt disk_kv={} disk_snap={} tree={} kv_adopted={}/{} snap_adopted={}/{} skipped={}+{}",
                b.disk_used_bytes(),
                b.snap_disk_used_bytes(),
                b.tree_len(),
                ra.adopted,
                n_kv,
                rb.adopted,
                n_snap,
                ra.skipped.len(),
                rb.skipped.len()
            );
            owl_shared::log_info!(
                "store",
                "磁盘层:总池 {}MiB(KV 与快照共享)· 目录 {} · 回填内容 KV {}/{} 快照 {}/{} 条 · 隔离 {}+{} 条(内容惰性读回)",
                cfg.knobs.disk_pool_size,
                disk_root,
                ra.adopted,
                n_kv,
                rb.adopted,
                n_snap,
                ra.skipped.len(),
                rb.skipped.len(),
            );
            for (p, why) in ra.skipped.iter().chain(rb.skipped.iter()) {
                owl_shared::log_warn!("store", "磁盘回填隔离 {}:{why}", p.display());
            }

            let rep = &mut b.adopt_disk_chains(&idxs)?;
            // **把磁盘链恢复成 SessionTable 账**：盘上没有 session_id，
            // 用 tail ChainHash 派生稳定内部 id；请求进来后
            // `match_idle_session` 才能命中盘上的 C，admission 才会把它
            // 当可复用前缀而不是 cold。
            let (restored, restore_skipped) = b.restore_disk_sessions(&idxs, &idx_stamps)?;
            owl_shared::log_info!(
                "store",
                "boot 会话账恢复:{} 条（跳过 {restore_skipped}；盘上无 session_id，id 由 tail hash 派生）",
                restored
            );
            // 链重建后做快照**层内容**对账（Host 无内容 / Disk 无文件）。
            //
            // **不因“无 KV 边界”在 boot 期出账**（2026-12-04 用户裁决的延伸）：
            // 盘是 cache，快照是加速面 —— 边界 KV 可能稍后才被 adopt/重建，
            // 先删只会丢掉可复用面。真正配对失守由召回路径兜底：
            // `reuse_face` 要求末块有快照且 KV 在场，恢复不了就 fresh 重算。
            let (repaired, fixed) = b.reconcile_snapshot_layers(false)?;
            if repaired + fixed > 0 {
                owl_shared::log_info!(
                    "store",
                    "boot 快照配对对账:补登记 {repaired} / 改层或出账 {fixed}"
                );
            }
            owl_shared::log_debug!(
                "kv-move",
                "boot-rebuild chains={} blocks={} skipped={} truncated={} tree={} disk_kv={}",
                rep.chains,
                rep.blocks,
                rep.skipped.len(),
                rep.truncated.len(),
                b.tree_len(),
                b.disk_used_bytes()
            );
            // **树容量对账**(2026-11-01 P1 收尾):adopt 之后树里到底留了几条、上限多少。
            // 少了 = `cache_cap` 把链根裁掉(树只能从根连续匹配 ⇒ 复用面归零),
            // 这是"盘上 3072 块却只匹到 184"这类问题的第一现场。
            owl_shared::log_info!(
                "store",
                "树对账:adopt 后 entries={} cap={}(设备池 {} 槽 × 份额 + 宿主槽)",
                b.tree_len(),
                b.tree_cap(),
                b.slots_total(),
            );
            owl_shared::log_info!(
                "store",
                "跨重启复用:索引 {} 条 ⇒ 重建 {} 链 / {} 块 · 跳过 {} · 截断 {}",
                idxs.len(),
                rep.chains,
                rep.blocks,
                rep.skipped.len(),
                rep.truncated.len()
            );
            for (what, why) in &rep.skipped {
                owl_shared::log_warn!("store", "链重建跳过({what}):{why}");
            }
            for (what, n) in &rep.truncated {
                owl_shared::log_info!(
                    "store",
                    "链截断({what}):盘上只覆盖前缀 {n} 块(其余内容不在盘上)"
                );
            }
            // **盘对账(只读,不删)**（2026-11-01 用户裁决:@"不要一启动就跑去删"）。
            //
            // 删除的时机 = **真正要写盘、需要腾地方的那一刻**（`disk_spill_plan_kv` /
            // `spill_snap_to_disk` 的腾位重试里）—— 那里本来就在检查容量。
            // 启动期只报事实:物理实占 / 账上 / 配额;超了也不动手(此刻还不知道
            // 这一轮要用哪条链,贸然删等于赌)。
            let kv_p = crate::mem::dir_bin_bytes(&attach.kv_root);
            let snap_p = crate::mem::dir_bin_bytes(&attach.snap_root);
            owl_shared::log_info!(
                "store",
                "盘对账(只读):KV 物理 {:.0} MiB / 账上 {:.0} MiB / 共享总池 {} MiB · \
                 快照 物理 {:.0} MiB / 账上 {:.0} MiB / 共享总池 {} MiB \
                 (超配额不在此删;下次写盘腾位时按 LRU + 未入账先清)",
                kv_p as f64 / 1048576.0,
                b.disk_used_bytes() as f64 / 1048576.0,
                (cfg.knobs.disk_pool_size << 20) >> 20,
                snap_p as f64 / 1048576.0,
                b.snap_disk_used_bytes() as f64 / 1048576.0,
                cfg.knobs.disk_pool_size,
            );
        }
        b
    };
    // **V0/V1:计划与准入账交叉校验**（plan 投影必须与 StoreCore::open 的入参逐字一致）。
    bank.attach_memory_plan(memory_plan.clone())?;

    // **KV 前缀复用的 boot 门**（2026-12-13 §42）：混合模型（GDN/PLE 逐槽状态）
    // 的复用**必须有状态快照** —— 命中点要恢复 GDN conv/rec + PLE conv，否则
    // 状态对不上 ⇒ 复用轮的输出与重算不一致（实测：`prefix_cache=true` +
    // `snap_device_slots=0` 时 `cached_tokens` 恒 0，引擎每轮自己放弃复用，
    // 客户端以为开了缓存、实际全量重灌 —— 与 `image_evict` 同一类"静默失约"）。
    if cfg.knobs.prefix_cache && cfg.knobs.snap_device_slots == 0 {
        let hybrid = dev.pool.gdn_layer_count() > 0 || dev.pool.has_ple_state();
        if hybrid {
            return Err(ModelError::Msg(
                "[store] prefix_cache = true 在混合模型（GDN/PLE 逐槽状态）上需要 \
                 [store.gdn] snap_device_slots > 0：命中点必须恢复 GDN/PLE 状态，\
                 否则复用不可用（每轮全量重灌）且同 prompt 输出不逐位。\
                 推荐 snap_device_slots = 2~4 + ram_pool_size >= 1024（快照沉淀到宿主）"
                    .into(),
            ));
        }
    }
    // **前缀无感删除的 boot 门**(2026-10-23;2026-10-26 只保留 leave-gap):
    // 开了就必须具备执行面 —— ① 视觉塔(图像段识别 / m-RoPE 位置自证)
    // ② 分页池(f16 或 fp8-e4m3)③ 前缀缓存(按内容取回旧链)。
    // 任缺 = **拒启**(静默降级 = 客户端以为删了不重算、实际每轮全量重灌)。
    if cfg.knobs.image_evict {
        if dev.boot.vlm.is_none() {
            return Err(ModelError::Msg(
                "[vision] image_evict = true 需要 [vision] enabled = true(图像段识别依赖视觉档)"
                    .into(),
            ));
        }
        if !dev.pool.geom.paged {
            return Err(ModelError::Msg(format!(
                "[vision] image_evict = true 需要分页 KV 池（f16/fp8-e4m3/int8）\
                 (paged={} kv_dtype={:?} dtype={:?})",
                dev.pool.geom.paged, dev.pool.geom.kv_dtype, dev.pool.geom.dims.dtype
            )));
        }
        // **pad 词校验**(模型敏感项,必须恰 1 token):空串 = 运行时自动挑;
        // 显式给值 ⇒ boot 期就验(不符 = 拒启,别拖到第一张图才炸)。
        if !cfg.knobs.image_evict_pad.is_empty() {
            let tok = cfg.knobs.image_evict_pad.as_str();
            match tokenizer.try_encode(tok) {
                Ok(v) if v.len() == 1 => {}
                Ok(v) => {
                    return Err(ModelError::Msg(format!(
                        "[vision] image_evict_pad = {tok:?} 必须恰 1 token(实测 {} tok:{v:?})",
                        v.len()
                    )));
                }
                Err(e) => {
                    return Err(ModelError::Msg(format!(
                        "[vision] image_evict_pad = {tok:?} 编码失败:{e}"
                    )));
                }
            }
        }
        owl_shared::log_info!(
            "boot",
            "前缀无感删除:开({} 池;leave-gap 保留位置洞、不改 K;可删图像段页对齐 pad = {:?};页 {} tok)",
            if dev.pool.geom.is_int8() {
                "int8"
            } else if dev.pool.geom.is_fp8() {
                "fp8-e4m3"
            } else {
                "f16"
            },
            if cfg.knobs.image_evict_pad.is_empty() {
                "(自动)"
            } else {
                cfg.knobs.image_evict_pad.as_str()
            },
            dev.pool.geom.page
        );
    }

    // **消息边界快照的分隔符解析**(2026-10-24):
    // 代码里不写死 `<|im_start|>`;优先用显式 `[store].snap_msg_delim`,
    // 空串则回退模型声明 `ChatFormat.im_open`。这里 boot 期只 tokenize 一次,
    // 运行期扫 prompt_ids 时只传 `&[u32]`。
    let msg_snap_on = cfg.knobs.prefix_cache && cfg.knobs.snap_device_slots > 0;
    if !msg_snap_on {
        owl_shared::log_info!(
            "boot",
            "消息边界快照：无消费者（prefix_cache/snap_device_slots=0）⇒ 不切块、不拍快照"
        );
    }
    let msg_open_ids = if msg_snap_on {
        let delim = if cfg.knobs.snap_msg_delim.is_empty() {
            tokenizer.chat_format().im_open.clone()
        } else {
            cfg.knobs.snap_msg_delim.clone()
        };
        if delim.is_empty() {
            owl_shared::log_warn!(
                "boot",
                "消息边界快照：分隔串为空且模型 ChatFormat.im_open 为空 \
                 ⇒ 回退旧的粗锚点策略(消息边界快照不生效)"
            );
            Vec::new()
        } else {
            let ids = tokenizer.try_encode(&delim).map_err(|e| {
                ModelError::Msg(format!(
                    "[store].snap_msg_delim 无法 tokenize({delim:?}): {e}"
                ))
            })?;
            if ids.is_empty() {
                owl_shared::log_warn!(
                    "boot",
                    "消息边界快照：分隔串 {delim:?} 编码为空 \
                     ⇒ 回退旧的粗锚点策略"
                );
            } else {
                owl_shared::log_info!(
                    "boot",
                    "消息边界快照:开 · delim={delim:?} → {} token {:?} · snap_tail_keep={} · min_span={}",
                    ids.len(),
                    ids,
                    cfg.knobs.snap_tail_keep,
                    SNAP_MSG_MIN_SPAN
                );
            }
            ids
        }
    } else {
        Vec::new()
    };

    owl_shared::log_info!(
        "boot",
        "快照准入:每会话总上限 {} 张(Tail {} + History;设备+宿主+盘;Transient 不计) ·          单会话 GPU 上限 {} 张(0 = 不额外限制)",
        cfg.knobs.snap_session_cap,
        cfg.knobs.snap_tail_keep,
        cfg.knobs.snap_session_device_cap
    );

    let boot = crate::engine::BootCtx {
        probes: cfg.knobs.probes,
        tok: tokenizer,
        msg_open_ids,
        cfg,
        seq: BOOT_SEQ.fetch_add(1, std::sync::atomic::Ordering::SeqCst) + 1,
    };
    // 草稿 ring 标签账：行数 = GDN 行容量（与 `gdn.gdn_slots` 同源）
    let gdn_rows = dev.pool.geom.gdn_slots;
    Ok(Engine {
        boot,
        ingress: crate::sched::turn::Ingress::new(),
        store: bank,
        draft_ring: crate::spec::DraftRuntime::new(gdn_rows),
        pending_out: None,
        pending_unlinks: crate::mem::PendingUnlinks::new(),
        bt_owner: None,
        device: match link {
            Some(l) => crate::engine::DeviceSet::new_pipeline(
                dev,
                peer.ok_or_else(|| ModelError::EngineInvariant {
                    what: "into_running: 给了 StageLink 但 peer 缺席".into(),
                })?,
                l,
            ),
            None => crate::engine::DeviceSet::new(dev, peer),
        },
        telemetry: crate::engine::Telemetry::new(),
        #[cfg(test)]
        fault_drop_restore_after_plan: false,
        #[cfg(test)]
        fault_drop_capture_victim: false,
    })
}

/// **图族 face 数**(spec depth 列表 → 句柄数)。
///
/// 每个 active depth 需要 fold(depth 张)+ propose(depth+1 张) + verify(1 张)；
/// 自适应档两档 = 各自的 fold/propose + 两张 verify。另加 DFlash2 单图 1 张。
/// 第一张 verify 用 `vface`，其余从本预算里领 ⇒ 预算只算**额外** verify。
fn fleet_faces(
    depths: &[usize],
    dflash_rings: usize,
    m2_slots: usize,
    qwen4_mtp_buckets: usize,
) -> usize {
    // DFlash2 propose + 切档收割图(刀3;非 DFlash2/未切档 = 0)
    // + M2 合批族：**每个批宽各一张批 verify 图 + 一张同宽直折图**
    //   （S3 清理后 per-ring verify/fold 已删；宽度 = {1, 2, max}）。
    let slots = m2_slots.max(1);
    let mut n = dflash_rings.saturating_mul(2) + 1;
    for (i, &d) in depths.iter().enumerate() {
        n += d.max(1) + (d + 1);
        if i == 0 {
            // **propose 短族**（2026-12-14 刀 A3）：nominal 档多一套 chain=0 桶
            n += d + 1;
        } else {
            n += 1; // 额外 depth 的 verify face
        }
    }
    // 批宽族：{1,2,max} 各 2 张（verify + 直折 fold）
    let n_widths = if slots > 2 { 3 } else { 2 };
    n += n_widths * 2;
    // **Qwen4 内建 MTP 的草稿步图**（t = 1..=depth+1 各一张；W20 §38.10）
    n += qwen4_mtp_buckets;
    n
}

/// **rank 束**(S4 ⑤-K2/K3):一个 rank 的**全部**状态 —— 模型件 + 执行环境 +
/// 运行态 + 状态池 + 图族。`EngineBuilder::run`(单卡)与 `TpEngine`(双 rank)
/// 共用同一装配(`boot_rank`)与同一执行码(设备侧体 = 本类型的方法)。
///
/// # 结构(2026-10-21 S4:装载期事实 / 运行态两分)
///
/// 一个 rank 的状态其实有**两种寿命**:
/// - `RankBoot`:装载期定型,之后**只读**(权重/rope/几何/环境/tp/视觉塔);
/// - 运行态:池([`StatePool`])/ 图族([`GraphFleet`])/ spec 域([`SpecRuntime`])
///   + 草稿覆盖账([`crate::spec::DraftCover`])/ DFlash2 延迟队列,
///     它们会分配、捕获、回放、换页 —— 只有这些需要 `&mut`。
///
/// 分开之后,"谁能改什么" 在签名上就看得见:设备侧方法拿 `&self` 只能读权重/环境,
/// 要动设备资源必须显式 `&mut` 那三件。
pub(crate) struct RankDev<D: DeviceClient> {
    /// 装载期事实(只读)
    pub(crate) boot: RankBoot,
    /// **段角色**（PP；单卡/TP = `Whole`）。执行面（prefill/decode/verify）
    /// 按它决定入口（ids vs 4 条流）与出口（head vs 流）。
    pub(crate) role: owl_models::layers::qwen4::StageRole,
    /// **当前求值相位**(`env.phase` 的可变部分)。
    ///
    /// 为什么单独立出来:整份 `EnvProvider` 只在 `phase` 上可变 —— 其余
    /// (量化/硬件档/几何/分页)是 boot 期事实。把这一位提成显式字段后,
    /// `env()` = 只读基座 + 本相位(值语义交给解释器),
    /// 相位游标由 [`Self::set_phase`] 单点推进。
    pub(crate) phase: owl_models::env::EvalPhase,
    /// 状态块池(KV/GDN/快照;按 dims 分配)
    pub(crate) pool: StatePool,
    /// **解释器跨 eval 块池**（2026-12-16 持久化）。
    ///
    /// 旧口径 = 每次 eval 新建（`EvalCtx::Owned`）⇒ 每个 prefill chunk 七十多
    /// 次**真分配**（`cuMemAllocAsync` 是流序的 = 每次都把主机扣到设备追上）。
    /// 解释器是递归 boxed future ⇒ 每次真往返要重 poll 整条链（代价 ≈ 往返数 ×
    /// 链深）⇒ 主机时间被放大成一个 eval 的量级。跨 chunk 复用 ⇒ 真分配 ≈ 0。
    ///
    /// 零 = 关（该 rank 退回旧口径）。
    pub(crate) interp_pool: Option<owl_models::interpreters::planner::BlockPool>,
    /// **上一 chunk 申请的 arena**（2026-12-17；输入束 / QSA 步表各一张）。
    ///
    /// 为什么延到下一 chunk 才还：`alloc_layout`/`free_layout` 都是**服务端命令**，
    /// 而这些段被本 chunk 的核读 —— free 与消费同流（COMPUTE）⇒ 服务端按流序
    /// 真释放即可，但**错误路径**（prefill 中途 `?`）拿不到机会归还；把 id 留到
    /// `drain_interp_pool`（末 chunk / 出错）或下一 chunk 起点统一还，才是确定归宿。
    /// 释放发生在下一 chunk 的写之前 ⇒ 同一地址被池重发也安全（流序已过）。
    pub(crate) pending_chunk_arenas: Vec<u64>,
    /// 图族(捕获完成 / eager 降级;每 rank 自成一族)
    pub(crate) graphs: GraphFleet<D>,
    /// 引擎级 spec 运行态(模式/深度/草稿器)
    pub(crate) spec_rt: SpecRuntime,
    /// **DFlash2 prefill encode 的延迟队列**（2026-11-13）。
    ///
    /// 草稿 KV 只服务首 token 之后的 spec propose，**不参与首 token**。
    /// 旧实现把 encode 放在 prefill chunk 内 ⇒ 首 token 前白等 ~264ms。
    /// 这里把 tap 根块挂起，`execute_prefill` 在 `sample_and_emit` 之后
    /// 再统一 encode；根块不 free（arena/中间块仍按原路回收）。
    pub(crate) pending_dflash: Vec<PendingDflash>,
    /// 挂起队列的 token 数（cap = 4096，避免长冷 prefill 把 tap 根块攒爆）
    pub(crate) pending_dflash_tokens: usize,
    /// **草稿 ring 连续覆盖区间**（turn 域；prefill/encode 热路径逐写推进）。
    pub(crate) draft_cover: crate::spec::DraftCover,
    /// **PLE 运行时**（Qwen4：cfg + 行布局 + pinned host 表；`None` = 无 PLE）
    pub(crate) ple: Option<crate::ple::PleRuntime>,
    /// **视觉塔的按 grid CUDA 图**（`[vision] graph`；2026-12-07）：
    /// 小网格首图捕获，后续同 grid 只 htod 像素 + 回放。
    pub(crate) tower_graphs: VlmTowerGraphs,
    /// **逐步 logits top-K 落盘**（`[probes] logit_dump`；空 = 关）。
    /// 放 rank 设各而不是 `StepProbes`：后者是 `Copy` 纯开关盒，String 路径
    /// 一进去就破 `Copy`（同 `spec_rt.q_dump` 先例）。
    pub(crate) logit_dump: crate::debug::LogitDump,
}

/// 视觉塔的 CUDA 图档：键 = `(t,h,w)`。
///
/// `None` = 该网格**判过不可捕获**（尺寸超限 / 捕获失败）—— 不再重试，
/// 走 eager。值 = 已捕获图 + 稳定的像素叶与输出块（都在图的 slab 里）。
#[derive(Default)]
pub(crate) struct VlmTowerGraphs {
    pub(crate) map: std::collections::HashMap<(usize, usize, usize), Option<VlmTowerGraph>>,
}

/// 一张已捕获的塔图（叶/输出块地址在图的 slab 内，回放期恒定）。
pub(crate) struct VlmTowerGraph {
    pub(crate) graph: owl_iface::contract::GraphId,
    /// 像素叶（每图 htod 原位填；`[rows, patch_flat]` F16）
    pub(crate) px: owl_iface::contract::Bytes,
    /// 塔输出 `merged [rows/4, out_hidden]`（图的根块）
    pub(crate) out: owl_iface::contract::Bytes,
}

/// 一条待编码的 DFlash2 tap 根块（只存根 + 重建视图所需的标量）。
pub(crate) struct PendingDflash {
    pub root: owl_models::contract::Bytes,
    pub t: usize,
    pub n_tp: usize,
    pub d_model: usize,
    pub dtype: owl_models::Dtype,
    pub base: usize,
    /// 本会话的 DFlash2 草稿 ring 号（= 活跃 turn 的 GDN 行号；并发隔离）。
    pub ring: usize,
}

/// **装载期定型、运行期只读**的 rank 事实(权重是分片的,每 rank 一份)。
///
/// 纪律:本结构的字段**任何运行期代码都不许写**(只能在 `boot_rank` 构造);
/// 因此字段可直接读,不需要 setter —— 只读性由类型 + 构造点保证。
pub(crate) struct RankBoot {
    /// 模型声明树
    pub(crate) model: Arc<dyn CausalModel>,
    /// rope 表(Replicate;每 rank 一份设备表)
    pub(crate) rope: Rope,
    /// **分片 spec**(形状单源;池与层同源)
    pub(crate) spec: ModelSpec,
    /// 解释器执行环境**基座**(相位除外;相位住 `RankDev::phase`)
    pub(crate) env: owl_models::env::EnvProvider,
    /// 张量并行上下文(本 rank 的;`None` = 单卡)—— 执行面所有求值调用
    /// 把它传给解释器(行并行 allreduce 注入靠它;装配期填入,烘进每张图)
    pub(crate) tp: Option<owl_models::module::TpCtx>,
    /// **步级探针**（`[probes]`；boot 一次解析、之后只读）。
    ///
    /// 为什么放在 boot 面：`RankDev` 的执行码（prefill/decode 各相）要按探针门
    /// 决定"要不要多一次 D2H/落盘"，而它拿不到 `Engine.boot`。放这里 = 与
    /// rope/env 同寿命的只读事实，不会在热路径上被改。
    pub(crate) probes: crate::engine::StepProbes,
    /// **视觉塔装配**(`[vision] enabled`;Some = VLM)。塔是 prefill-only 的
    /// 额外权重;文本 `model` 与它是同一份 Arc(见 `Vlm::from_model`)。
    pub(crate) vlm: Option<std::sync::Arc<owl_models::vlm::Vlm>>,
}

impl<D: DeviceClient> RankDev<D> {
    /// 当前求值环境 = boot 基座 + 本相位(**值语义**;直接交给解释器)。
    ///
    /// 为什么不返回 `&EnvProvider`:解释器吃的是按值传的 env(相位要在调用点
    /// 定住,不随后续 `set_phase` 漂移)。
    pub(crate) fn env(&self) -> owl_models::env::EnvProvider {
        self.boot.env.with_phase(self.phase)
    }

    /// 当前相位(相位栈保存/恢复用)。
    pub(crate) fn phase(&self) -> owl_models::env::EvalPhase {
        self.phase
    }

    /// 推进相位游标(不碰图族 —— 图族相位由引擎 [`crate::Engine`]
    /// 同步推进;两处语义不同,不能隐式联动)。
    pub(crate) fn set_phase(&mut self, p: owl_models::env::EvalPhase) {
        self.phase = p;
    }
}

/// **发出 `flashinfer_fi_plan_sync`**(族虚拟算子;唯一发射点)。
///
/// 语义 = “让 FI 族把 `spec` 对应的调度表刷进它的 int_ws”(图不烘表档每步必做)。
/// 为什么是算子而不是专属命令(2026-11-01 用户裁决):它是**族内的一次函数调用**
/// (host planner + 一次 H2D),与 cuBLAS 封装同形 ⇒ 走转发面;设备契约不再为
/// 某个族背一条专表。回执块必须是传进去的哑输出(不写,仅保契约)。
pub(crate) async fn launch_fi_plan_sync<D: DeviceClient>(
    face: &mut D,
    out: owl_iface::contract::Bytes,
    spec: owl_iface::contract::FiPlanSpec,
) -> Result<()> {
    let want_id = out.id;
    let msg = owl_kernels::family::flashinfer::plan_sync_msg(
        out,
        spec.t,
        spec.ctx_total,
        spec.hq,
        spec.hkv,
        spec.hd,
        spec.page,
        spec.window_left,
        spec.seq_slice(),
    );
    let got = face.launch(msg).await?;
    if got.id != want_id {
        return Err(ModelError::Msg(format!(
            "FI plan 表同步:回执输出块 {} ≠ 哑输出 {}",
            got.id, want_id
        )));
    }
    // 哑输出不写、不读；它由 `GraphPlan::fi_plan_out` 持有并在 `close()` 释放，
    // **不能在这里 free**：图每步复用它，提前释放会让下一次 plan_sync 拿到
    // 已回收的块 id（真机：第一次成功、第二次 500 块不在账本）。
    Ok(())
}

/// **准入地板自洽门**（F-07；纯配置，装配最早期）。
///
/// 非 Strict 地板只有选择层在场才能兜住；配置路径由
/// `dense_floor_of` 归一成 Strict，这里兜测试/直构 knobs 的档。
/// 单源：`assemble_budget` 也调本函数（不再各写一份判据）。
fn check_dense_floor_gate(cfg: &EngineConfig) -> Result<()> {
    if !cfg.knobs.dense_floor.is_strict() && !cfg.knobs.kvmem_virtualization {
        return Err(owl_iface::contract::ModelError::Msg(
            "boot: 非 Strict 的 dense_floor 需要**显式开启虚拟化** \
             ([kvmem].select_decode = true **且** select_partial = true)—— \
             地板语义只有选择层在场才能兜住;两者任一为假就响亮拒,不静默降级"
                .into(),
        ));
    }
    Ok(())
}

/// **boot 配置定形门**(S6a;纯判据,任何设备动作之前)。
///
/// 这些组合一旦放进运行期才爆,现场都很难查(0.8B 桶门 IMA / 首个 verify
/// 步越界 / 图档瓦与表内容不同构)。集中在这里 = 坏配置毫秒级拒。
fn boot_knobs_check(cfg: &EngineConfig, _tp: Option<&owl_models::module::TpCtx>) -> Result<()> {
    check_dense_floor_gate(cfg)?;
    // **算子族装配参数:装配期下发**(2026-10-19 桶门立案;2026-11-01 分层修正)。
    //
    // 双源曾分叉:引擎旋钮 `knobs.fi_plan_restore`(桶图用它决定"图自携 vs
    // host 步前刷表")与后端 `DiagOpts.fi_plan_restore`(家族用它决定"窗内
    // 烘不烘 restore 节点")各读各的。测试档只设前者 ⇒ 家族按 false 跑
    // ⇒ **图里没有 restore 节点、引擎又不刷表** ⇒ 回放读到上一个 plan 的
    // 调度表 ⇒ 0.8B 桶门 IMA(`q_indptr[5]` 越界)/错值。
    // 单源 = 引擎旋钮(生产两处同源于 `[dispatch]`,行为不变;测试/直连档
    // 以后者为准)。写点已移到 boot_rank 的 **env 感知之后**(见下方
    // `kernel_cfg::apply(..., boot_arch)`)，仍早于任何 plan/图捕获。
    //
    // ⚠️ 这两项**不走 `DeviceClient`**(2026-11-01 用户裁决):那是设备能力契约,
    // 装不下"某个族的 prefill 走哪条臂"这类算子级事实 —— 摆在 trait 上只能给
    // 缺省空实现 = 静默托管。现形状 = 族自己拥有配置面,引擎装配期唯一写者。
    // **合批档自洽门**(B5.1;2026-10-20):每会话一格 GDN + 单卡 AR 语义未审
    if cfg.knobs.max_batch > 1 {
        if cfg.knobs.max_batch > 8 {
            return Err(owl_iface::contract::ModelError::Msg(format!(
                "max_batch({}) > 8:逐行 token 输出走 Concat 8 槽",
                cfg.knobs.max_batch
            )));
        }
        if cfg.knobs.gdn_slots < cfg.knobs.max_batch {
            return Err(owl_iface::contract::ModelError::Msg(format!(
                "gdn_slots({}) < max_batch({})—— 合批每会话要一格 GDN 状态",
                cfg.knobs.gdn_slots, cfg.knobs.max_batch
            )));
        }
        if cfg.knobs.select_decode || cfg.knobs.select_partial {
            return Err(owl_iface::contract::ModelError::Msg(
                "max_batch > 1 与选择层视图不共戴天(M1 页表按行铺)".into(),
            ));
        }
    }
    // **投机深度定形门**(2026-10-16):verify 块 = `depth + 1` 行,而首轮
    // 拼接核的输入槽数是**声明面事实**(`CONCAT_ROWS_SLOTS` = 8)⇒ depth 超界
    // 会在**首个 verify 步**才爆(且那时树已经 pad 到错槽数)。
    // 放在**任何设备动作之前**(连草稿器都不加载)⇒ 坏配置毫秒级拒。
    if cfg.knobs.draft.depth >= owl_models::kernel::CONCAT_ROWS_SLOTS {
        return Err(owl_iface::contract::ModelError::Msg(format!(
            "[spec] depth = {} 超界:verify 行数 = depth+1 必须 ≤ {}(首轮拼接槽数);\
             请调小 depth(或关 spec 走 dumb 草稿)",
            cfg.knobs.draft.depth,
            owl_models::kernel::CONCAT_ROWS_SLOTS
        )));
    }
    Ok(())
}

/// **每 turn 工作集派生 + 池下限校验 + 自证行**(S6a)。
///
/// 语义:配置只写 `workspace_per_req`(token),这里派生成三件(页/字节/召回 top-k),
/// 再按"并发 × (工作集 + chunk) ≤ 池页数"校验(仅虚拟化档)。
fn boot_pool_floor(
    cfg: &mut EngineConfig,
    pool: &StatePool,
    s: usize,
    plan_pool_tokens: usize,
) -> Result<()> {
    let cfg: &mut EngineConfig = cfg;
    let page_bytes = pool.block_bytes().max(1);
    let (ws_pages, ws_bytes) = EngineKnobs::derive_turn_ws(
        cfg.knobs.workspace_per_req,
        pool.geom.page,
        page_bytes,
        &mut cfg.knobs,
    )?;
    // chunk 增量页 / 每 turn 页 / 并发下限(与下面的池校验**同一批数**)
    let keep_pages = cfg.knobs.select_sink + cfg.knobs.select_recent;
    let chunk_pages = cfg.prefill_chunk.div_ceil(pool.geom.page.max(1)).max(1);
    // **驻留尾预算 = max(视图尾, 索引暂存尾)**：
    // - 生产档（`coverage_probe=false`）视图只在**末边界**装配 ⇒ 视图尾 1 chunk；
    // - 索引暂存不能跟着 `recall_every` 长大（r16 会把 256 块钉在池里）⇒
    //   `index_cadence` 上限 4 chunk；这些块在调和 keep 里受保护。
    let view_tail_pages = if cfg.knobs.coverage_probe {
        chunk_pages * cfg.knobs.recall_every.max(1)
    } else {
        chunk_pages
    };
    let index_tail_pages = chunk_pages * cfg.knobs.index_cadence();
    let resident_tail_pages = view_tail_pages.max(index_tail_pages);
    let per_turn = ws_pages.max(1) + resident_tail_pages;
    let n_active = cfg.knobs.gdn_slots.max(1);
    let need = per_turn * n_active;
    let vm_on = cfg.knobs.kvmem_virtualization;
    // **boot 自证行**(装配期无条件打):工作集口径与三件派生一次打全 ——
    // 配置里只写 token,这一行告诉你它变成了几页/几字节/多少找回预算。
    // 打印用 `eprintln!`(取证行惯例):`log_*` 宏在无 `log` feature 的
    // 测试/探针构建里被**编译剔除**(`if false`)—— 自证行必须在探针里可见。
    //
    // 地板一列打**装配后的真值**(A7):非虚拟化档 = `Strict`,虚拟化档 =
    // 工作集页数或显式 MiB 换来的页数 —— 不再拿 `ws_bytes` 冒充地板。
    let floor_desc = match cfg.knobs.dense_floor {
        owl_store::TurnFloor::Strict => "Strict(全 ctx 页)".to_string(),
        owl_store::TurnFloor::Pages(n) => {
            format!("{n} 页 = {} KiB/turn", (n * page_bytes) >> 10)
        }
    };
    owl_shared::log_info!(
        "turn-ws",
        "每 turn 工作集 = {} tok = {} 页 = {} KiB(页 {} tok / {} KiB)⇒ \
         常驻 {} 块 = 保底 sink {} + recent {} + 分层 {} + 召回 top-k {};准入地板 = {};\
         池下限 = {} 并发 × (工作集 {} + 驻留尾 {} 页[视图 {} / 索引 {}] = {} 页) = {} 页(池 {} 页){}\
         (改工作集只动 `[kvmem].workspace_per_req`;`select_blocks` 是派生量)",
        cfg.knobs.workspace_per_req,
        ws_pages,
        ws_bytes >> 10,
        pool.geom.page,
        page_bytes >> 10,
        ws_pages,
        cfg.knobs.select_sink,
        cfg.knobs.select_recent,
        cfg.knobs.select_stratified.min(ws_pages - keep_pages),
        ws_pages - keep_pages - cfg.knobs.select_stratified.min(ws_pages - keep_pages),
        floor_desc,
        n_active,
        ws_pages,
        resident_tail_pages,
        view_tail_pages,
        index_tail_pages,
        per_turn,
        need,
        pool.geom.nb,
        if !vm_on {
            "(非虚拟化档:不做池下限校验)"
        } else if pool.geom.nb >= need {
            " ✓"
        } else {
            " ✗"
        }
    );
    owl_shared::log_info!(
        "turn-ws",
        "verify 视图上限 = {} tok(0 = 跟随 workspace;只裁 verify,decode 不动)",
        if cfg.knobs.verify_view_tokens == 0 {
            cfg.knobs.workspace_per_req
        } else {
            cfg.knobs.verify_view_tokens
        }
    );
    if cfg.knobs.verify_view_tokens > 0 {
        owl_shared::log_warn!(
            "turn-ws",
            "verify_view_tokens={} 是实验档:只裁 verify 视图,实测会改变草稿接受/输出;\
             生产保持 0(16k+8k 实测 AL 1.90 但输出退化)",
            cfg.knobs.verify_view_tokens
        );
    }
    if cfg.knobs.kvmem_virtualization {
        if pool.geom.nb < need {
            return Err(owl_iface::contract::ModelError::Msg(format!(
                "boot: 设备池 {} 页装不下 {n_active} 并发 × {per_turn} 页 = {need} 页\
                 (每 turn = workspace_per_req {} tok = {} 页 + chunk {chunk_pages} 页;\
                  其中工作集由 sink {} + recent {} + top-k {} 组成);\
                 pool_tokens={} page={} —— 调大池 / 减工作集 / 降 gdn_slots\
                 (响亮拒:跑起来必 Exhausted)",
                pool.geom.nb,
                cfg.knobs.workspace_per_req,
                ws_pages,
                cfg.knobs.select_sink,
                cfg.knobs.select_recent,
                cfg.knobs.select_blocks,
                plan_pool_tokens,
                pool.geom.page
            )));
        }
        // **准入地板缺省 = 本 turn 工作集页数**(不是 0 页!)
        //
        // 地板语义 = "本 turn 至少多少 KV **页**直接驻留设备"。并发档下若给 0,
        // N 个 turn 会各自被无条件准入、然后互抢池 ⇒ 抖动;给工作集页数
        // = "每个进来的 turn 都先留出它自己那套",与上面的池下限算式**同源**
        // (同一套页数)。显式给了 `[kvmem].dense_floor_mib` 则尊重显式值。
        // (两件都**已由 `derive_turn_ws` 按池页宽填好** —— 这里不再二次算式。)
        let _ = ws_bytes;
        owl_shared::log_warn!(
            "boot",
            "KVMem 虚拟化档:**池 = {} tok / {} 页** vs 上下文 {} tok / {} 页 ⇒ 超卖 {:.2}×;\
             并发上限 {} × 每 turn {} 页(工作集 {} tok=sink{}+recent{}+top-k{} + chunk {}) = {need} 页;\
             每页 {} KiB;准入地板 = {} / turn;宿主 {} MiB",
            pool.geom.nb * pool.geom.page,
            pool.geom.nb,
            s,
            s.div_ceil(pool.geom.page.max(1)),
            s as f64 / (pool.geom.nb * pool.geom.page).max(1) as f64,
            n_active,
            per_turn,
            cfg.knobs.workspace_per_req,
            cfg.knobs.select_sink,
            cfg.knobs.select_recent,
            cfg.knobs.select_blocks,
            chunk_pages,
            page_bytes / 1024,
            floor_desc,
            cfg.knobs.ram_pool_size,
        );
        // ℹ️ **超池上下文 = 稀疏读；机制已修，只剩覆盖率**(2026-10-28 定谳)。
        //
        // 旧结论（"可用上下文 = 池容量、64k 起 out=1"）的根因是 **FI 的
        // `ctx_total` 口径错配**（喂核 `ctx_base+t` 绝对口径 vs 建表
        // `view_tokens+t`）⇒ 越 `indptr` 读越界页号。已修 + 硬断守卫
        // （`exec/prefill_chunk.rs`；台账 `26-10-28-KVMem-位置定谳与三修.md` §6）。
        //
        // 修后实测：108k prompt 在单卡 3090（池 47.7k）上正确答题；160k 需要
        // `workspace_per_req ≥ 8192`（可见性门 7 小节：ws4096 3/7 → ws8192 5/7
        // → ws16384 6/7）。⇒ **本条不再是"限流"提示，而是"调工作集"提示**。
        let usable = pool.geom.nb * pool.geom.page;
        if cfg.knobs.select_partial && s > usable {
            owl_shared::log_info!(
                "boot",
                "ℹ️ KVMem 超卖档：池 {} tok × 超卖 {:.2}×（max_context_length={}）—— 超池后走**稀疏读**\
                 （2026-10-28 修 `ctx_total` 口径错配后**不再退化成 out=1**）。\
                 长上下文的杠杆 = `[kvmem].workspace_per_req`：可见内容 ≈ 它的大小\
                 （72k 文档实测 ws=4096 43% / 8192 71% / 12288+ 86% 小节召回）。\
                 全文通读类任务仍建议非超卖 TP2 档。",
                usable,
                s as f64 / usable as f64,
                s
            );
        }
    }
    Ok(())
}

/// **装配后门**(S6a):依赖"图族已建"的组合检查。
fn boot_post_check<D: DeviceClient>(
    spec: &crate::spec::SpecRuntime,
    graphs: &GraphFleet<D>,
    model: &dyn CausalModel,
) -> Result<()> {
    // ── DFlash2 spec × 无 verify 图 = **boot 拒启**(2026-10-14 修)──
    // DFlash2 的 verify 路径**硬依赖 verify 图**(taps 取自图的输出槽,
    // 见 `exec/spec.rs`)。捕获失败 / `[graph] no_graph = true`(含
    // eager 诊断档)下 verify 图 = None ⇒ 原行为是**首个 spec 轮
    // panic**(`dflash 模式要求 verify 图(taps 输出)`)→ 引擎线程退役
    // (实测:第二个请求收到「引擎退役」)。即"捕获失败 → eager 逃生"
    // 这条路径对 DFlash2 既不可用、也**死得太晚**(跑到一半才炸)。
    // ⇒ 收口为**装配期拒启**:要跑该档就显式 `[spec] depth = 0`
    // 注:`dflash_tap_count > 0` ⟺ DFlash2 模式(taps 是主路径;二分开关已退役)。
    if spec.mode == SpecMode::DFlash2
        && spec.dflash_tap_count > 0
        && graphs.verify_of(spec.depth).is_none()
    {
        return Err(owl_iface::contract::ModelError::Msg(
            "DFlash2 spec 需要 verify 图(taps 输出),但本档未建图\
             ([graph] no_graph = true 或捕获失败)。请二选一:去掉 no_graph,\
             或显式关闭该档([spec] depth = 0)"
                .to_string(),
        ));
    }

    // ── 词表切 × 草稿档（DFlash2/MTP）= **boot 拒启**（P1.1 × P2.1，2026-10-19）──
    // 两族的草稿头都**共享 target 的 lm_head**（`dflash2.rs` 的 propose /
    // `mtp.rs` 的 `embed.lm_head_matmul`），且选择面按**全量 vocab** 索引
    // （DFlash2 码本 [vocab, rank] / MTP argmax stride = vocab）⇒ 词表切档下
    // 草稿 logits 只剩半表：候选塌到半词表。
    // **实测**（3080 对，depth=7）：AL 2.4 → 1.4 ⇒ B4 降级把 spec 档拖到裸
    // decode（**104 → 40 t/s**）。该组合的解 = 草稿选择面半表化（两 rank 各出
    // 候选 + host 合并 + 码本行偏移）——**未施工** ⇒ 此档**响亮拒**
    // （静默放行 = 用户跑出“投机失效”的黑盒）。
    // dumb 草稿无头 ⇒ 不受影响；`depth = 0` ⇒ 无草稿档。
    // ── 词表切 × 草稿档：**DFlash2 图档已支持 / 其余仍拒**（P1.1 × P2.1）──
    // 两族的草稿头都**共享 target 的 lm_head**（`dflash2.rs` / `mtp.rs`），
    // 选择面按**全量 vocab** 索引 ⇒ 切档后草稿 logits 只剩半表（实测
    // AL 2.4→1.4 ⇒ 降级裸 decode 104→40 t/s）。
    // **已解**：DFlash2 **图档** —— propose 图出半表 top-16 候选 + proj，
    // host 合并两 rank 候选（rank1 id + half），rank0 跑 select（全表域）。
    // **仍拒**：MTP（未做）/ DFlash2 无图（eager 降级档，未做）。
    if matches!(spec.mode, SpecMode::DFlash2 | SpecMode::Mtp)
        && model.logits_vocab() != model.vocab_size()
    {
        let dflash_graph_ok = spec.mode == SpecMode::DFlash2 && graphs.has_dflash();
        if !dflash_graph_ok {
            return Err(owl_iface::contract::ModelError::Msg(
                "词表切(runtime.tp_vocab_split)与**本草稿档**不兼容：".to_string()
                    + "草稿头共享 target lm_head ⇒ 切档后草稿 logits 只剩半表。\
                       已解 = DFlash2 **图档**（需 `[graph] no_graph = false` 且捕获成功）；\
                       未解 = MTP / DFlash2 eager 降级档。\
                       请二选一：关 runtime.tp_vocab_split，或换到已解档。",
            ));
        }
    }

    Ok(())
}

/// **执行环境 + spec 域 + 选核快照 + KV 清单门**(S6a)。
///
/// 纪律:引擎 = 环境事实来源(硬件档/几何/量化都在这里合入),算子层零探测。
async fn boot_env_and_spec<D: DeviceClient + 'static>(
    face: &mut DeviceHandle<D>,
    cfg: &EngineConfig,
    rm: &RankModel,
    tp: Option<&owl_models::module::TpCtx>,
) -> Result<(
    ModelDims,
    owl_models::env::EnvProvider,
    Option<owl_models::env::KvQuant>,
    crate::spec::SpecRuntime,
)> {
    let (hq, hkv, hd) = rm.spec.full_heads;
    let (nk, hk, nv, hv) = rm.spec.gdn_heads;
    let dims = ModelDims {
        hq,
        hkv,
        hd,
        nk,
        hk,
        nv,
        hv,
        hidden: rm.spec.hidden,
        dtype: rm.spec.dtype,
    };
    owl_shared::log_info!(
        "tp-shape",
        "rank dims: hq={hq} hkv={hkv} hd={hd} nk={nk} hk={hk} nv={nv} hv={hv} hidden={} inter={} vocab={} (rank/world={})",
        rm.spec.hidden,
        rm.spec.inter,
        rm.spec.vocab,
        tp.map(|t| format!("{}/{}", t.plan.rank(), t.plan.world()))
            .unwrap_or_else(|| "1/1".into())
    );

    // 解释器执行环境(EnvProvider;E1.5 抽象):旋钮携带(入口经
    // from_config 填充)+ 硬件档自 iface 合入(被动律:引擎 = 环境事实来源)
    //
    // **代际真值 = `device_arch()`**(2026-10-27 代际单源):`op_env()` 是同步面,
    // 它只能复读“句柄上次问到的值” —— 首次必须在这里问一次,顺带把 server boot
    // 变成显式先行(`sm_count` 同律)。未提供该口的面(CPU/无卡测试)直接报错
    // —— 不退到“默认 sm86”(那正是之前 `[kernel-env] arch=Sm86` 写死的来源)。
    let mut env = cfg.knobs.env;
    match face.device_arch().await {
        Ok(arch) => {
            env.hw = owl_models::env::HwEnv::Cuda(arch);
            owl_shared::log_info!(
                "boot",
                "设备代际 = {arch}({} · {})",
                arch.family(),
                arch.caps().summary()
            );
        }
        // 纯 host 面(CPU/mock/无卡测试):本来就没硬件档 ⇒ 保持 `HwEnv::Cpu`
        Err(_) if face.op_env().is_none() => {}
        // 有 GPU 面却答不出代际 = 拒启(不静默落回默认代际)
        Err(e) => {
            return Err(ModelError::Msg(format!(
                "boot 代际感知失败(GPU 面已就绪但 device_arch 不可用): {e}"
            )));
        }
    }
    // 设备 SM 数(与代际同律:引擎 = 环境事实来源,选核层零探测)。
    // 0 = host/无卡测试;INT8 PTH decode 只在有真值时按 SM 选 nparts。
    match face.sm_count().await {
        Ok(n) => env.sm_count = n,
        Err(_) if face.op_env().is_none() => {}
        Err(e) => {
            return Err(ModelError::Msg(format!(
                "boot SM 数感知失败(GPU 面已就绪但 sm_count 不可用): {e}"
            )));
        }
    }
    // 模型几何事实合入(2026-10-13 P4:算子准入的几何门对账面)——
    // 与 hw 同律:引擎 = 环境事实来源,算子层零探测
    env.kv.head_dim = hd;
    // hkv=0 是声明错误（不是"未知"）—— 静默落 0 会让 OpEnv/选核面拿 0 组
    // 继续跑，比拒启难查（F-13）。
    env.kv.grp = hq.checked_div(hkv).ok_or_else(|| {
        ModelError::Msg(format!(
            "boot: full_heads 声明 hkv = 0(hq = {hq})—— 无法计算 GQA 组数"
        ))
    })?;
    // 逐张量计划(GGUF)不注入单值 —— 计划的**真源**已在构造期烧进层容器
    // (`PlanSource::Keyed`);此字段只服务"单一方案"档位的一致性/准入面。
    if let Some(q) = rm.quant_plan {
        env.quant = q;
    }
    // ------------------------------------------------------------------
    // **代际准入门**(2026-10-27 用户裁决:权重格式定算子族,代际只做门)
    //
    // 判据表 = `owl_kernels::driver::{OpFamily, Admit}`(选核唯一出口拥有);
    // 投影/裁决 = `owl_models::admit`。
    //
    // **为什么还要一处 boot 级 pre-check**(2026-10-27 实测):逐算子那道门在
    // `KernelEnvironment::resolve()`(= 走 `driver::resolve` 的族),但 **GDN chunked
    // 六核(`cumsum/kkt/merge/wu/h/o`)是按资产名直发的,不经过 resolve** —— 只留
    // 算子级门时 `gdn_chunked + spec` 仍能起机(实测)。所以:
    //   · 算子级门 = 权威(每个走 picker 的族逐条拦,报的是真核名);
    //   · 本 pre-check = 覆盖"不走 picker"的族 + **在装权重之前**快速拒启。
    // 两处调的是**同一张表**,不存在第二套规则。
    // ------------------------------------------------------------------
    match owl_models::admit::check_env(&env, rm.quant_plan, cfg.knobs.draft.depth) {
        Ok(summary) => owl_shared::log_info!("admit", "{}", summary),
        Err(why) => return Err(ModelError::Msg(why)),
    }
    // FI 面启用(量化恒 = 主池;影子池已删,本值只作"启用 + 池量化"携带)
    // FI 面启用条件 = **能力条件**(f16/fp8-e4m3 池 + paged 页表),不是开关:
    // 2026-10-13 起配置面无 flashinfer 选项,FI 恒启用(env.attn.fi 仅门/诊断用)
    // INT8 不走 FI(自有 int8 prefill/decode 核),fi_quant = None。
    let fi_quant = if env.attn.fi
        && env.kv.paged
        && rm.spec.dtype == owl_models::tensor::Dtype::F16
        && matches!(
            env.kv.quant,
            owl_models::env::KvQuant::None | owl_models::env::KvQuant::Fp8E4M3
        ) {
        Some(env.kv.quant)
    } else {
        None
    };

    // **INT8 KV 的结构性约束**(2026-11-03):当前核只覆盖 hd=256/page=32、
    // 无投机、无选择层/索引/图像删除。违反 = 装配期拒启(不静默回退)。
    if env.kv.quant == owl_models::env::KvQuant::Int8 {
        if dims.hd != 256 || env.kv.page != 32 || !env.kv.paged {
            return Err(ModelError::Msg(format!(
                "[store.kv] kv_dtype=\"int8\" 只支持 hd=256/page=32/paged,得 hd={} page={} paged={}",
                dims.hd, env.kv.page, env.kv.paged
            )));
        }
        // verify 已接线（2026-11-03 P1）：INT8 复用
        // owl_int8_decode_gqa_tc_split + owl_int8_decode_reduce（B=T，256 片，
        // f32 partial/stat），T=depth+1 行各自一条 bt8 页链/逐行 lens；
        // 不再拒绝 spec。
        if cfg.knobs.env.attn.force_naive_prefill {
            return Err(ModelError::Msg(
                "[store.kv] kv_dtype=\"int8\" 不支持 force_naive_prefill(naive 路径按 f16/fp8 池寻址)".into(),
            ));
        }
        // index/coverage 的 host 回读、select_decode 的页表/视图、select_partial
        // 的稀疏 prefill、image_evict 的页链搬移都已走格式多态
        // （KvPageCodec / pool_layout 四件套）。select_partial 的稠密 prefill
        // 另有一条 INT8 专属路径：块表必须按 chunk 从会话链重建，不能读
        // turn 起点写死的 `bt_leaf`（见 prefill_chunk::dense_int8_bt_values）。
        // 2026-11-04 结案：INT8 视觉/`image_evict` 的失败不是 m-RoPE/
        // 页搬移/W4A8 批形状，而是与非末块 KV/GDN 写相关的漏 event。
        // `prefill_chunk_enqueue` 在 INT8 末块前加一次 sync 后：
        //   - 无 evict：grounding 36/36、slope 0.9989/0.9995、hit@16px 100%；
        //   - 带 `owl_evict`：36/36、slope 0.9981/0.9990、hit@16px 100%。
        // 因此不再对 INT8 + image_evict 单独拒启；页链搬移走既有
        // KvPageCodec/pool_layout 多态。
        owl_shared::log_info!(
            "boot",
            "KV 池 int8(K int8 [nb,page,hkv,hd] / V token-major [nb,page,hkv,hd] / Kscale per-token / Vscale per-token;无 V shadow)"
        );
    }

    // spec 域装载(spec_runtime.rs:模式三态裁决 + 草稿器 + 草稿 rope;
    // E5-M2b/C7 —— depth>0 且检查点有 mtp.* → Mtp;dumb 诊断位 → Dumb;
    // 否则 Off 回落 DecodeBatch,无草稿器不白发 verify 税)
    let mut spec = crate::spec::load_spec_runtime(
        face,
        SpecBootInput {
            depth_raw: cfg.knobs.draft.depth,
            // **PP 首段**（2026-12-16 M5）：只持 spec 骨架（depth + verify 图），
            // 不持草稿器；草稿/head/接受在末段。逐步收紧见 spec_runtime 注。
            staged_first: rm
                .model
                .as_any()
                .downcast_ref::<owl_models::layers::qwen4::Qwen4Model>()
                .is_some_and(|m| m.stage_role() == owl_models::layers::qwen4::StageRole::First),
            family: cfg.knobs.draft.family,
            dflash2_dir: cfg.knobs.draft.dflash2_dir.as_deref(),
            mtp_dir: rm.mtp_dir.as_deref(),
            spec: &rm.spec,
            model: &rm.model,
            dumb: cfg.knobs.draft.dumb,
            draft_kv_dt: if cfg.knobs.draft.kv_quant == owl_models::env::KvQuant::Fp8E4M3 {
                owl_models::contract::Dtype::F8E4M3
            } else {
                owl_models::contract::Dtype::BF16
            },
            draft_window: cfg.knobs.draft.draft_window,
            draft_ring_reserve: cfg.knobs.draft.draft_ring_output_reserve,
            mtp_window: cfg.knobs.draft.mtp_window,
            mtp_sink: cfg.knobs.draft.mtp_sink,
            mtp_window_min_ctx: cfg.knobs.draft.mtp_window_min_ctx,
            mtp_ring: cfg.knobs.draft.mtp_ring,
            mtp_chain_reuse: cfg.knobs.draft.mtp_chain_reuse,
            adaptive_depth: cfg.knobs.draft.adaptive_depth,
            depth_min: cfg.knobs.draft.depth_min,
            depth_max: cfg.knobs.draft.depth_max,
            depth_switch_ctx: cfg.knobs.draft.depth_switch_ctx,
            adaptive_min_tpr: cfg.knobs.draft.adaptive_min_tpr,
            lookup: cfg.knobs.draft.lookup,
            lookup_skip_propose: cfg.knobs.draft.lookup_skip_propose,
            dflash_walk: cfg.knobs.draft.dflash_walk,
            q_alpha: cfg.knobs.draft.q_alpha,
            q_floor: cfg.knobs.draft.q_floor,
            q_host: cfg.knobs.draft.q_host,
            q_dump: cfg.knobs.draft.q_dump.clone(),
            lookup_nmin: cfg.knobs.draft.lookup_nmin,
            lookup_nmax: cfg.knobs.draft.lookup_nmax,
            lookup_nstrong: cfg.knobs.draft.lookup_nstrong,
            lookup_agree: cfg.knobs.draft.lookup_agree,
            lookup_widen_min: cfg.knobs.draft.lookup_widen_min,
            // 草稿共享的 target 事实(GGUF 草稿声明校验 + 码本行数)
            target: owl_models::formats::gguf::TargetFacts {
                vocab: rm.spec.vocab,
                layers: rm.spec.layer_types.len(),
                hidden: rm.spec.hidden,
            },
            // P2.1-a:本 rank 的 TP 计划(单卡 = None ⇒ 旧行为)
            tp: tp.as_ref().map(|c| c.plan),
            load: cfg.knobs.load.clone(),
            // 草稿环境基底(已合入目标几何/硬件档;草稿只覆盖 hd/grp)
            base_env: env,
            // **Qwen4 内建 MTP**（`blk.nextn.*` 已在模型里）：草稿头不另装检查点，
            // 只需一个事实 —— `mtp_h` 出口宽度（`hc*hidden`；0 = 非 Qwen4 MTP）。
            // 模型在 spec 装载**之前**已装好（`rm.model`）⇒ 此处 direct 取事实。
            qwen4_mtp_h: rm
                .model
                .as_any()
                .downcast_ref::<owl_models::layers::qwen4::Qwen4Model>()
                .and_then(|m| m.mtp.as_ref().map(|t| t.h_cols()))
                .unwrap_or(0),
            // **草稿头子集档**（`[spec] mtp_draft_vocab`）：boot 建子集头时消费；
            // `full` = 关子集（W22 之前的行为）。
            mtp_draft_vocab: cfg.knobs.draft.mtp_draft_vocab,
            // **草稿打分头的前缀行数上限**（`[spec] mtp_head_rows`；0 = 全表）。
            // 只接 int8-row 头 —— 头型是装载期事实，随 `head_quant` 一起过门。
            mtp_head_rows: cfg.knobs.draft.mtp_head_rows,
            // 头型能力交给模型自己答（int8 行头 / GGUF 块头两种都能做行前缀）
            head_rows_ok: rm.model.embed().head_rows_capable(),
        },
    )
    .await?;

    // **KernelSelectionEnv 快照**(2026-10-20):boot 事实投影给 picker。
    // 必须在此处冻结(硬件/几何/量化/spec 已定,池/图尚未分配);之后
    // `EnvProvider::op_env()` 只读这份快照,不再从散字段重算。
    let features = owl_models::kernel_env::FeatureCaps {
        vision: cfg.knobs.vision,
        spec_depth: spec.depth,
        tp_ranks: tp.as_ref().map(|c| c.plan.world()).unwrap_or(1),
        head_int8: matches!(
            cfg.knobs.head_quant,
            owl_shared::config::HeadQuant::RtnInt8Row
        ),
        head_int4: cfg.knobs.head_quant == owl_shared::config::HeadQuant::RtnInt4G32,
        dense_w4: cfg.knobs.dense_quant == owl_shared::config::DenseQuant::W4a16,
        main_kv: Some(owl_models::kernel_env::KvCaps::from_env(&env)),
        draft_kv: (spec.depth > 0)
            .then(|| owl_models::kernel_env::KvCaps::from_env(&spec.draft_env)),
        tag_wildcard: cfg.knobs.tag_wildcard,
    };
    if let Some(k) = owl_models::kernel_env::KernelSelectionEnv::from_env(&env, features) {
        owl_shared::log_info!("kernel-env", "target: {}", k.describe());
        env.kernel_env = Some(k);
    }
    // 草稿有自己的几何(hd=128 / grp):快照必须从 draft_env 单独投影。
    // MTP 复用标准 attention 核，其 F16 链池声明在 `kv.main.*`
    // 命名空间（KnHD）；因此草稿快照的 main_kv 事实 = 草稿自己的 F16 池，
    // 而不是 target 的 fp8 池。DFlash2 仍按草稿池 tag 走。
    let mut draft_features = features;
    if spec.mode == SpecMode::Mtp {
        draft_features.main_kv = Some(owl_models::kernel_env::KvCaps::from_env(&spec.draft_env));
    }
    if let Some(k) =
        owl_models::kernel_env::KernelSelectionEnv::from_env(&spec.draft_env, draft_features)
    {
        owl_shared::log_info!("kernel-env", "draft:  {}", k.describe());
        spec.draft_env.kernel_env = Some(k);
    }

    // B6.2:主 KV 池 fp8 承载(draft_kv_dtype / kv_dtype → env.kv.quant)
    // KV 池清单门(收口律机器门;E1 2026-10-17 改为**声明面投影**):
    // 期望集从每个算子的 `POOL` 声明(`池名/布局/dtype`)投影出来,逐个
    // 核 `.cu` 源在场;缺声明/缺源 = 装配失败(池 dtype 改造漏网即启动
    // 即拦,不等 E2E 红灯)。原手抄核名清单已删(新池核忘写清单 ⇒ 门
    // 静默变窄的那种形状)。
    owl_models::kernel::kv_manifest_gate(
        owl_models::kernel::kv_pool_dtype(env.kv.quant, dims.dtype),
        env.attn.fi,
    )?;
    if env.kv.quant == owl_models::env::KvQuant::Fp8E4M3 {
        owl_shared::log_info!("boot", "KV 池 fp8 e4m3(容量减半/ctx 翻倍;读核 *_fp8 变体)");
    }

    Ok((dims, env, fi_quant, spec))
}

/// **开池前的图 slab 上界**（MiB）——与 `GraphFleet::assemble` 的图族计数同源。
///
/// **唯一真源**：开池预留、`MemoryPlan` 日志、捕获后的 WARN 对账都读这里；
/// 不再拿 `GRAPH_SLAB_BUDGET`（捕获前占位常数）当预算判据。
///
/// 图 slab 是**长期持有**的捕获缓冲（每图一份），而 KV 池在捕获**之前**就开
/// ⇒ 旧实现只在捕获后看余量：好档靠运气，坏档「起得来、首请求 OOM」。这里把
/// **确定的图族计数**扣进 `vram_activation_reserve`（上界：捕获失败只会多留，
/// 不会少留）；捕获后的 `free ≥ 256MiB` 门仍作为兜底。
///
/// 计数（每 rank；DFlash2 的 select 仅 rank0，这里按两 rank 取上界）：
/// - session 1；
/// - 每 depth：verify 1 + fold 1；仅 MTP 另有 propose(depth+1)；
/// - M2：批 verify/fold_batch 各按「捕获宽 {1, 2, max}」计数
///   （S3 清理后 per-ring verify/fold 已删）；
/// - DFlash2：propose + select = 2 × max_batch；
/// - 合批 decode 1（max_batch>1）。
///
/// 单图档 = 64MiB（`capture_slab_mb = 0`/None 的兜底）；批 verify 图固定 128MiB
/// （`plan_verify` 的 `batch_mode` 显式档）。
fn planned_graph_slab_mb(cfg: &EngineConfig, spec: &crate::spec::SpecRuntime) -> u64 {
    if cfg.knobs.no_graph {
        return 2; // 无捕获：只剩 session/warmup 的极小余量
    }
    let slots = cfg.knobs.max_batch.max(1);
    let mut n = 1usize; // session
    let mut batch_verify = 0usize;
    if spec.depth > 0 {
        for d in spec.depth_candidates() {
            // verify：T≥9 的档要多占一个 slab 档（QSA chunk 的 part 缓冲 ∝ T，
            // 见 `graph_fleet::plan_verify` 的 slab_mb 注）
            n += if d >= 8 { 2 } else { 1 };
            n += 1; // fold（单图覆盖全部 rows）
                    // Qwen4 内建 MTP 的草稿步是 **eager**（未入图，L0 阶段）⇒ 不预留
                    // propose 图族；否则每档白扣 (d+1)×64 MiB 的捕获 slab。
                    // Qwen4 内建 MTP 的草稿步是 **eager**（未入图）⇒ 不预留 propose 图族；
                    // 其余 Mtp 档（GGUF/外部头）逐档要 (d+1) 张。长窗口档也一样。
            if spec.mode == SpecMode::Mtp && !spec.is_qwen4_mtp() {
                n += d + 1; // propose 族（逐档，见 graph_fleet 注）
            }
            if spec.is_qwen4_mtp() {
                n += 3; // 草稿步桶形图（t = 1..=3）
            }
        }
        if crate::mem::M2_BATCH_VERIFY && slots > 1 {
            let n_widths = if slots > 2 { 3 } else { 2 }; // {1,2} / {1,2,max}
            n += 2 * n_widths; // 批 verify + 直折 fold_batch
            batch_verify = n_widths;
        }
    }
    if spec.mode == SpecMode::DFlash2 {
        n += 2 * slots; // propose + select（select 只 rank0；取两 rank 上界）
    }
    if slots > 1 {
        n += 1; // 合批 decode
    }
    let unit = match cfg.knobs.cuda.capture_slab_mb {
        Some(mb) if mb > 0 => mb as u64,
        _ => 64,
    };
    let n_plain = n.saturating_sub(batch_verify) as u64;
    // 批 verify 图 w≤4 = 128MiB；w=8（rows=64）在 graph_fleet 抬到 256MiB。
    let batch_verify_mb = batch_verify as u64 * 128 + u64::from(slots > 4) * 128;
    n_plain * unit + batch_verify_mb
}

/// **PoolPlan 构造**(S6a):把配置/spec/几何折成池的分配需求。
// 结构性豁免(2026-11-02 clippy 清理):派发/契约 ABI:参数表就是调用面,拆结构体会把每个调用点变成二次装箱
#[allow(clippy::too_many_arguments)]
fn boot_pool_plan(
    cfg: &EngineConfig,
    s: usize,
    env: &owl_models::env::EnvProvider,
    spec: &crate::spec::SpecRuntime,
    fi_quant: Option<owl_models::env::KvQuant>,
    tp: Option<&owl_models::module::TpCtx>,
    live_baseline_per_card: u64,
    vram: VramSnapshot,
) -> crate::mem::PoolPlan {
    // **自动档**(2026-10-22):配置项已删除;生产恒自动 = `StatePool::alloc`
    // 按剩余显存算出的 cap。`EngineKnobs.pool_tokens` 只作**测试覆写**
    // (None/0 = 自动;>0 = 小池门)。
    let pool_auto = cfg.knobs.pool_tokens.is_none_or(|n| n == 0);
    let pool_tokens = cfg.knobs.pool_tokens.filter(|n| *n > 0).unwrap_or(s);
    // **图 slab 开池前扣除**（2026-11-27）：图族计数上界 × 单图档；旧实现只在
    // 捕获后看 free ⇒ 过卖档能起但首请求 OOM。并入 reserve（warmup/碎片同池）。
    let planned_graph_mb = planned_graph_slab_mb(cfg, spec);
    owl_shared::log_info!(
        "boot",
        "开池前图 slab 预留:{}MiB（图族计数上界；capture_slab_mb={:?}）",
        planned_graph_mb,
        cfg.knobs.cuda.capture_slab_mb
    );
    let plan = crate::mem::PoolPlan {
        seq_tokens: s,
        pool_tokens,
        pool_auto,
        // 自动池的并发份数 = 活跃 turn 上限（`max_batch`）。1 = 旧单会话语义。
        pool_sessions: cfg.knobs.max_batch.max(1),
        // **锁①门控**:只有虚拟化真的开着(配置显式 `select_decode` +
        // `select_partial`)才允许池小于上下文 —— 否则链超出池容量必
        // `Exhausted`(无洞可停,即无选择层可挤)。
        pool_overcommit: cfg.knobs.kvmem_virtualization,
        query_replay: cfg.knobs.query_replay,
        kv: env.kv.quant,
        fi_quant,
        draft_kv: if cfg.knobs.draft.kv_quant == owl_models::env::KvQuant::Fp8E4M3 {
            owl_models::env::KvQuant::Fp8E4M3
        } else {
            owl_models::env::KvQuant::None
        },
        mtp_qsa: spec.is_qwen4_mtp(),
        // P2.1-b:草稿池几何(**分片后**;来自草稿声明 + 本 rank 计划)
        draft_geom: spec.draft_geom,
        // 草稿 ring 的一轮输出预留；与 spec_runtime 的 ring_cap 同源
        draft_ring_reserve: cfg.knobs.draft.draft_ring_output_reserve,
        // 治理器按卡摊 `live`(TP2 下 LIVE 含两卡之和;2026-10-19 定谳)
        tp_ranks: tp.as_ref().map(|c| c.plan.world()).unwrap_or(1),
        // 两 rank 各自的池前 live 基线（per-device 账）
        live_baseline_per_card: Some(live_baseline_per_card),
        // 本 rank 的 total/free/live 快照（池容量唯一读数）
        vram,
        // 草稿池 dtype 同源(量化族 BF16 / 未量化族 F16;见 spec_runtime::draft_dt)
        draft_dt: spec.draft_dt,
        spec_mode: spec.mode,
        spec_depth: spec.depth,
        mtp_ring: spec.mtp_ring,
        xqa_verify: matches!(
            cfg.knobs.env.attn.verify_arm,
            owl_shared::config::VerifyArm::Xqa
        ),
        // B-3e-2:部分驻留档**不带 XQA**(页表语义不共戴;见上方醒目告知)
        xqa_decode: matches!(
            cfg.knobs.env.attn.decode_arm,
            owl_shared::config::DecodeArm::Xqa
        ) && !cfg.knobs.select_partial,
        gdn_slots: cfg.knobs.gdn_slots,
        max_batch: cfg.knobs.max_batch,
        snap_device_slots: cfg.knobs.snap_device_slots,
        vram_budget: cfg.knobs.vram_budget,
        // 图 slab 预留并入单值预留（warmup/碎片/图长期持有同池）。
        vram_activation_reserve: cfg
            .knobs
            .vram_activation_reserve
            .saturating_add(planned_graph_mb),
        // prefill 瞬态 = 代码派生;旧档显式值仅作兼容覆盖。
        // prefill 瞬态 = 代码派生(不配置):chunk × 11/32 + 192。
        prefill_transient_mb: crate::mem::prefill_transient_mb(cfg.prefill_chunk),
        // B-2:选择层视图面(**生产档也要** —— 视图是 decode 的消费方;
        // 与诊断面 `coverage_probe` 解耦)
        select_view: cfg.knobs.coverage_probe || cfg.knobs.select_decode,
    };
    plan
}

/// **前缀缓存 × 快照面告警分流**（模型事实已知后）。
///
/// - 有 GDN/线性注意力：边界快照是恢复点，`snap_device_slots=0` ⇒ 命中率 0；
/// - 纯 attention（`nk=nv=0`）：页边界自洽，`reuse_face` 不需要快照，
///   `cached_tokens` 仍可正常命中（Spark-X2.6 实测 800/823）。
fn warn_prefix_cache_snapshot_gap(cfg: &EngineConfig, state_free: bool, has_swa: bool) {
    if !cfg.knobs.prefix_cache || cfg.knobs.snap_device_slots != 0 {
        return;
    }
    if state_free {
        if has_swa {
            owl_shared::log_warn!(
                "boot",
                "prefix_cache=true + sliding layers:命中时按窗口回灌最近 512 tok；\
                 选择层视图档跳过回灌(P3 限制)，该档勿把分支复用当完整 SWA 前缀语义"
            );
        }
        owl_shared::log_info!(
            "boot",
            "prefix_cache=true + snap_device_slots=0:纯 attention 模型无 GDN 状态 ⇒ \
             KV 前缀复用不需要边界快照（state-free）"
        );
    } else {
        owl_shared::log_warn!(
            "boot",
            "prefix_cache=true 但 snap_device_slots=0:混合/GDN 模型的边界快照不存在 \
             ⇒ reuse_face 会被裁到 0 ⇒ cached_tokens 结构性恒 0。\
             要前缀复用请设 snap_device_slots>=1(agent 10K 建议 4 + ram_pool_size>0)"
        );
    }
}

/// **KVMem 前置校验**(S6a):虚拟化三件套的自洽门(响亮拒,不静默降级)。
pub(crate) fn boot_kvmem_check(cfg: &EngineConfig) -> Result<()> {
    if cfg.knobs.snap_session_cap == 0 {
        return Err(owl_iface::contract::ModelError::Msg(
            "[store.gdn] snap_session_cap = 0 不再合法:0 会变成单会话无限快照 \
             ⇒ 长会话可吃光缓存池;必须显式给 >= 1 的每会话上限"
                .into(),
        ));
    }
    if cfg.knobs.snap_session_cap < cfg.knobs.snap_tail_keep {
        return Err(owl_iface::contract::ModelError::Msg(format!(
            "[store.gdn] snap_session_cap={} < snap_tail_keep={} \
             —— Tail 连续保留不能超过单会话快照总名额",
            cfg.knobs.snap_session_cap, cfg.knobs.snap_tail_keep
        )));
    }
    if cfg.knobs.snap_session_device_cap > 0 {
        if cfg.knobs.snap_session_device_cap > cfg.knobs.snap_session_cap {
            return Err(owl_iface::contract::ModelError::Msg(format!(
                "[store.gdn] snap_session_device_cap={} > snap_session_cap={} \
                 —— 单会话 GPU 上限不能大于该会话持久快照总上限",
                cfg.knobs.snap_session_device_cap, cfg.knobs.snap_session_cap
            )));
        }
        if cfg.knobs.snap_session_device_cap > cfg.knobs.snap_device_slots {
            return Err(owl_iface::contract::ModelError::Msg(format!(
                "[store.gdn] snap_session_device_cap={} > snap_device_slots={} \
                 —— 单会话 GPU 上限不能超过全局设备槽数",
                cfg.knobs.snap_session_device_cap, cfg.knobs.snap_device_slots
            )));
        }
        if cfg.knobs.image_evict && cfg.knobs.snap_session_device_cap < cfg.knobs.snap_tail_keep {
            return Err(owl_iface::contract::ModelError::Msg(format!(
                "[store.gdn] snap_session_device_cap={} < snap_tail_keep={} \
                 —— image_evict 要求连续 Tail 全部落在 GPU",
                cfg.knobs.snap_session_device_cap, cfg.knobs.snap_tail_keep
            )));
        }
    }
    // **Tail 必须能全部落在设备槽（2026-11-23 现场门；仅 image_evict 档硬拒）**：
    // `snap_tail_keep` 是“最近连续保留”的语义；设备槽只有 `snap_device_slots` 个。
    // tail > snap_device_slots 时，每轮 image_evict 删除旧图后，恢复点会落在被逐到
    // 宿主的 Tail 上 ⇒ `snap_ensure_resident` 在首 token 前回灌，实测
    // `srv.seg.swap` 2.7s/turn（1k 新增 token 的 TTFT 被抬到 8s）。
    // 这不是可接受的配置，必须响亮拒；要保留 N 张 Tail 就把 snap_device_slots 提到 >= N。
    if cfg.knobs.image_evict
        && cfg.knobs.prefix_cache
        && cfg.knobs.snap_device_slots > 0
        && cfg.knobs.snap_tail_keep > cfg.knobs.snap_device_slots
    {
        return Err(owl_iface::contract::ModelError::Msg(format!(
            "[store.gdn] snap_tail_keep={} > snap_device_slots={} —— Tail 连续快照必须全部落在设备槽；\
             否则 image_evict 后恢复点会从宿主回灌，2.8s 级 swap 进入 TTFT 关键路径。\
             把 snap_device_slots 提到 >= snap_tail_keep（或把 snap_tail_keep 降到 <= snap_device_slots）",
            cfg.knobs.snap_tail_keep, cfg.knobs.snap_device_slots
        )));
    }
    // **前缀复用的快照面**：有 GDN 的模型需要边界快照，纯 attention 不需要。
    // 模型事实在 `boot_env_and_spec` 之后才可知，故本门只留 snap=1 告警；
    // snap=0 的分流见 `warn_prefix_cache_snapshot_gap`（boot_rank 内调用）。
    if cfg.knobs.prefix_cache && cfg.knobs.snap_device_slots == 1 && cfg.knobs.ram_pool_size == 0 {
        owl_shared::log_warn!(
            "boot",
            "snap_device_slots=1 且 ram_pool_size=0:生成段 Transient 快照会顶掉唯一的 \
             durable 前缀边界(无宿主可下沉)⇒ 同会话续写可能仍命中最新尾快照, \
             但跨会话固定前缀会掉到 0。agent 档建议 snap_device_slots>=4 或 ram_pool_size>0"
        );
    }
    // **B-3e-2 前置校验**(响亮拒,不许静默):
    // ① 部分驻留会让会话链**出洞**(占位符)⇒ 必须有"懂洞"的消费方
    //    (视图页表)⇒ `select_decode` 必开;
    // ② XQA 裸 decode 臂的页表直接来自会话链(`xqa_pt_of`)⇒ 洞 = u32::MAX 当页号 =
    //    ILLEGAL_ADDRESS(27B Stage2 实测)。本档**自动关 XQA 并响亮告知**。
    // **下沉的前提 = 缓存树在场**(2026-10-19 实测定谳):
    // 下沉机制 = "缓存树 + 会话双持(refs==2) → decref → 缓存独占 → 下沉";
    // 而 `session.rs` 的 `cache_cap = if paged && prefix_cache { .. } else { 0 }`
    // ⇒ **prefix_cache 关着 ⇒ 缓存树禁用 ⇒ `insert_inc` 返空 ⇒ 块永远 refs==1
    // ⇒ 结构性不可沉**(实测:每 chunk 送 4 片、入树 0、下沉 0 块)。
    // 不许静默:开了 partial 却没开 prefix_cache = 配置错,拒启。
    if cfg.knobs.select_partial && !cfg.knobs.prefix_cache {
        return Err(owl_iface::contract::ModelError::Msg(
            "boot: `[kvmem].select_partial = true` 要求 `[store].prefix_cache = true` \
             —— 下沉靠「缓存树 + 会话双持」(refs==2)才能 decref 放给宿主;\
             关着 prefix_cache ⇒ 缓存树 cap=0 ⇒ 块永远 refs==1 ⇒ **一块都沉不下去** \
             (响亮拒:跑起来会白跑一趟还报 '不可沉 N 块')"
                .into(),
        ));
    }
    if cfg.knobs.select_partial && !cfg.knobs.select_decode {
        return Err(owl_iface::contract::ModelError::Msg(
            "boot: `[kvmem].select_partial = true` 要求 `select_decode = true` \
             (链上出洞后必须有视图消费方)—— 拒绝启动"
                .into(),
        ));
    }
    if cfg.knobs.query_replay {
        if !cfg.knobs.select_decode {
            return Err(owl_iface::contract::ModelError::Msg(
                "boot: `[kvmem].query_replay = true` 要求 select_decode = true                 (replay 必须在新视图上重跑)"
                    .into(),
            ));
        }
        if cfg.knobs.draft.depth > 0 {
            return Err(owl_iface::contract::ModelError::Msg(
                "boot: `[kvmem].query_replay = true` 当前只支持 spec.depth = 0                 (草稿环 replay 另立刀)"
                    .into(),
            ));
        }
    }
    // **视图化 verify 的臂门**(2026-10-23):`select_partial` 的链上有宿主占位符,
    // FI/XQA 的页表仍直接读会话链。配置层已拒;这里兜测试/手工构造的 EngineKnobs。
    if cfg.knobs.select_partial {
        if !matches!(
            cfg.knobs.env.attn.decode_arm,
            owl_shared::config::DecodeArm::OwlV2
        ) {
            return Err(owl_iface::contract::ModelError::Msg(
                "boot: `[kvmem] select_partial = true` 只支持 decode_arm = owlv2 \
                 (FI/XQA 页表读会话链,遇宿主占位符 = CUDA 700)"
                    .into(),
            ));
        }
        if cfg.knobs.draft.depth > 0
            && matches!(
                cfg.knobs.env.attn.verify_arm,
                owl_shared::config::VerifyArm::Xqa
            )
        {
            return Err(owl_iface::contract::ModelError::Msg(
                "boot: `[kvmem] select_partial = true` + 投机不支持 verify_arm = xqa \
                 (视图页表未实现);用 v2 或 fi"
                    .into(),
            ));
        }
    }
    if cfg.knobs.select_partial
        && matches!(
            cfg.knobs.env.attn.decode_arm,
            owl_shared::config::DecodeArm::Xqa
        )
    {
        owl_shared::log_warn!(
            "boot",
            "部分驻留档:本档**关掉 XQA 裸 decode 臂**(其页表语义读整条会话链,遇占位符 = 非法地址;\n                    \
             视图×XQA 的对接是挂账,不在此刀)—— 本档走 v2 分页 decode"
        );
    }
    Ok(())
}

/// **rank 设备侧装配(唯实现)**:几何 → 环境 → spec 域 → KV 写者门 →
/// 状态池 → 图族(warmup + 捕获)。
///
/// `tp` = 张量并行上下文(**必须在图捕获之前**传入 —— 捕获期拒三个 `Peer*`
/// 命令;staging 的 VMM 握手由调用方在更早完成,见 `tp.rs`)。
#[allow(clippy::arc_with_non_send_sync)]
/// **TP2 池几何协调**（两 rank 的池必须逐位相同；块表/图/页表跨 rank
/// 共享槽号）。两 rank 在 `boot_rank` 的**池前结算之后**交换各自的
/// `free`，取 min 作为池预算；对端在交换前失败 = 通道关闭 ⇒ 本 rank
/// 响亮返回（不静默用单边 free）。
/// **PLE 大表的跨 rank 段协调**（2026-12-05）：rank0 分配 pinned host 段后
/// 把 host 地址发给 rank1，rank1 只 `host_attach`（同进程 UVA）。
///
/// 与 [`TpPoolShare`] 同款 watch 通道；区别是这里传的是**地址**而不是显存数。
pub(crate) struct PleShare {
    tx: tokio::sync::watch::Sender<Option<u64>>,
    rx: tokio::sync::watch::Receiver<Option<u64>>,
}

impl PleShare {
    pub(crate) fn pair() -> (Self, Self) {
        let (tx0, rx0) = tokio::sync::watch::channel(None::<u64>);
        let (tx1, rx1) = tokio::sync::watch::channel(None::<u64>);
        (Self { tx: tx0, rx: rx1 }, Self { tx: tx1, rx: rx0 })
    }

    pub(crate) fn publish(&self, host: u64) -> Result<()> {
        self.tx
            .send(Some(host))
            .map_err(|_| ModelError::Msg("PLE 段协调:对端已退出".into()))
    }

    pub(crate) async fn wait(&mut self) -> Result<u64> {
        loop {
            if let Some(v) = *self.rx.borrow() {
                return Ok(v);
            }
            self.rx
                .changed()
                .await
                .map_err(|_| ModelError::Msg("PLE 段协调:对端在分配前退出".into()))?;
        }
    }
}

/// **两 rank 的池预算交换**（`watch` 双向；取 min）。
///
/// 用途两处，语义相同 —— “两侧必须拿到同一份池几何”：
/// - **TP**：交换池前 `free`（两 rank 页宽/预算取 min，块表共享）；
/// - **Layer Split（PP，2026-12-13 B1）**：交换**候选 `nb`**
///   （`StatePool::plan_nb` 的产物；两段取 min 后再 `alloc_nb`，
///   这样同一个块号在两段都合法）。
pub(crate) struct TpPoolShare {
    tx: tokio::sync::watch::Sender<Option<u64>>,
    rx: tokio::sync::watch::Receiver<Option<u64>>,
}

impl TpPoolShare {
    /// 两 rank 各持一支：rank0 = `(tx0, rx1)`，rank1 = `(tx1, rx0)`。
    pub(crate) fn pair() -> (Self, Self) {
        let (tx0, rx0) = tokio::sync::watch::channel(None::<u64>);
        let (tx1, rx1) = tokio::sync::watch::channel(None::<u64>);
        (Self { tx: tx0, rx: rx1 }, Self { tx: tx1, rx: rx0 })
    }

    pub(crate) async fn exchange(&mut self, v: u64) -> Result<u64> {
        self.tx
            .send(Some(v))
            .map_err(|_| ModelError::Msg("池协调:对端已退出".into()))?;
        loop {
            if let Some(other) = *self.rx.borrow() {
                return Ok(other.min(v));
            }
            self.rx
                .changed()
                .await
                .map_err(|_| ModelError::Msg("TP 池协调:对端在池前退出".into()))?;
        }
    }
}

#[allow(clippy::too_many_arguments)] // 显式参数按契约展开
pub(crate) async fn boot_rank<D: DeviceClient + 'static>(
    mut face: DeviceHandle<D>,
    cfg: &mut EngineConfig,
    rm: RankModel,
    tok: Option<&owl_models::tokenizer::Tokenizer>,
    tp: Option<owl_models::module::TpCtx>,
    live_baseline_per_card: u64,
    mut pool_share: Option<TpPoolShare>,
    mut ple_share: Option<PleShare>,
    t_run: std::time::Instant,
    role: owl_models::layers::qwen4::StageRole,
    // **PP 的 nb 等化**：两段各 plan_nb → 交换取 min → alloc_nb（块号共享）。
    // TP/单卡传 None（TP 仍是交换 free 的老路）。
    mut pp_nb: Option<TpPoolShare>,
) -> Result<RankDev<DeviceHandle<D>>> {
    boot_knobs_check(cfg, tp.as_ref())?;
    // **纯配置门前移**（F-01）：`boot_kvmem_check` 只读 knobs，必须在
    // 草稿装载/设备动作之前拒 —— 早前它排在 `boot_env_and_spec` 之后，
    // 坏配置要先把草稿权重拉起来才发现。
    boot_kvmem_check(cfg)?;
    // **NVFP4 已可进图**(2026-10-28 进图刀):原来这里有一条“NVFP4 ⇒ 自动
    // 关图捕获”的降级(因为本族发射前要回读 4B `ga`),alpha 设备化后不再需要。
    // 保留一句痕迹只为了将来排查“为何 NVFP4 档没图”——先看算子声明
    // (`ops/nvfp4.rs::CAPTURE`)再看这里;两者都必须是 `NoHostWork`。
    let mut phase = VramPhase::new();
    phase.mark(&mut face, "boot-rank:权重已装载").await;
    let s = cfg.max_context_length_tokens;
    // ⚠️ **已知缺口(§18.5 挂账①)**:CPU/mock 档若要跑引擎真前向,
    // `dtype` 不能简单归一为 F32 —— `kv_paged_policy(dtype)` 与
    // attn v2 scratch 注入都以**模型 dtype** 为前提(F32 ⇒ 无分页策略
    // ⇒ 走 legacy v1 臂 ⇒ attention.rs 的退役 panic)。所需修法:
    // 让分页策略/scratch 与执行域 dtype 解耦(单独一刀),不在 mock 刀里扫。
    let (dims, env, fi_quant, spec) = boot_env_and_spec(&mut face, cfg, &rm, tp.as_ref()).await?;
    let has_swa = rm.spec.layer_windows.iter().any(|w| *w > 0);
    warn_prefix_cache_snapshot_gap(cfg, dims.nk == 0 && dims.nv == 0, has_swa);
    // **Spark/SWA × KVMem 暂不支持（2026-12-03 用户裁决）**：
    // KVMem 是显存压力档的运行时驻留策略；Spark-X2.6 是端侧小模型，
    // SWA 层是固定环、不参与 host swap/选择。更硬的原因：当前 KVMem 的
    // swap/选择仍按“全链物理块 × 每层页片”工作，没有按 `KvPoolKind`
    // 分流；在 SWA 层上会越界/错页。禁止静默开启，直接拒启。
    if has_swa && (cfg.knobs.select_decode || cfg.knobs.select_partial) {
        return Err(owl_iface::contract::ModelError::Msg(
            "[kvmem] Spark/SWA 模型暂不支持 KVMem：sliding 层是固定环，\
             当前 KVMem 尚未按 Full/SWA 池分流（select_decode/select_partial 均须关闭）。\
             端侧 Spark 不需要 KVMem；请把两开关设为 false"
                .into(),
        ));
    }
    // 族装配参数必须在 env 感知之后、任何 plan/图捕获之前下发：
    // `fp8_native` 的唯一真值 = 运行期 `env.hw`（不是编译 feature）。
    let boot_arch = match env.hw {
        owl_models::env::HwEnv::Cuda(a) => Some(a),
        owl_models::env::HwEnv::Cpu => None,
    };
    apply(&cfg.knobs, cfg.max_context_length_tokens, boot_arch)?;
    phase.mark(&mut face, "env+spec(草稿/环境)").await;
    // 状态块(StatePool::alloc,零初始化;GDN 段每 turn 开始按格重置)。
    // KV 布局表驱动(kv_paged_policy;REQ-HW-01);块池容量 =
    // min(剩余显存 cap, max_context_length×并发 + 1 页)(knobs.pool_tokens 仅测试覆写)。
    // **池前 settle(2026-10-22)**:装载期临时块与 cudaMallocAsync
    // 缓存会残留到 `free@池` 的读数里;不排空则同一档
    // 不同 boot 的 cap 抖动(79k–116k)。先把它们还驱动/还 OS,再让
    // `pool_cap` 读 free —— 这是“池前 materialize/结算”的收口。
    let drained = face.drain_temp_pool().await;
    let trimmed = face.mem_pool_trim().await.unwrap_or(0);
    // **fresh free 回写**:`pool_cap` 读本 rank 的 `VramSnapshot`(由
    // `mem_info` 写入设备 account;全局 free 仅诊断镜像)。装载期分配
    // 模式不同会让缓存停在不同时刻 ⇒ 同一档 cap 抖 79k–116k。这里先
    // drain/trim,再 sync,最后用 `cuMemGetInfo` 刷新设备账,让池看到
    // **结算后的真值**。
    if let Err(e) = face.sync().await {
        owl_shared::log_info!("vram-pre-pool", "sync 失败(继续):{e}");
    }
    if let Ok((free, _total)) = face.mem_info().await {
        owl_shared::vram::free_set(free);
    }
    // **本 rank 的池前快照**(2026-10-24):`mem_info` 已把 free/total 写进
    // 设备 account;池容量只读这份,不再读进程级全局 FREE。
    let mut vram = face.vram_snapshot();
    if let Some(share) = pool_share.as_mut() {
        // 精确协调：本值已是**草稿装载 + 池前结算之后**的 free，另一
        // rank 的同相位值由 watch 通道交换；取 min 后两 rank 池几何
        // 逐位一致，不再需要 1 GiB 的保守安全边。
        let other = share.exchange(vram.free).await?;
        vram.free = vram.free.min(other);
    }
    owl_shared::log_info!(
        "vram-pre-pool",
        "temp_drained={drained} 块 · driver_trimmed={} MiB ⇒ free={} MiB",
        trimmed >> 20,
        vram.free >> 20
    );
    let plan = boot_pool_plan(
        cfg,
        s,
        &env,
        &spec,
        fi_quant,
        tp.as_ref(),
        live_baseline_per_card,
        vram,
    );
    phase.mark(&mut face, "pre-pool settle").await;
    // **池骨架 = `Pool` 类**(boot 相位;不加这个上下文就会落“未分类”桶 ——
    // 可见但无用)。作用域 RAII:块分配途中任何早退都会还原上下文。
    // **PP 的池页数等化**（2026-12-13 M2）：本段先按自己的免费显存/层表算
    // 候选 nb，与对端交换取 min，再按 min 分配 —— 这样同一个块号在两段都合法。
    let pp_nb = match pp_nb.as_mut() {
        None => None,
        Some(share) => {
            let planned = StatePool::plan_nb(
                dims,
                &rm.spec.layer_types,
                &rm.spec.layer_windows,
                &plan,
                cfg.prefill_chunk,
            )?;
            let nb = share.exchange(planned as u64).await? as usize;
            owl_shared::log_info!(
                "pp-pool",
                "本段候选 nb={planned} 页 → 两段取 min = {nb} 页（role={role:?}）"
            );
            Some(nb)
        }
    };
    let mut pool = {
        let _scope = face.scoped_ctx(Owner::System, AssetClass::Pool);
        match pp_nb {
            Some(nb) => {
                StatePool::alloc_nb(
                    &mut face,
                    dims,
                    &rm.spec.layer_types,
                    &rm.spec.layer_windows,
                    &plan,
                    cfg.prefill_chunk,
                    nb,
                )
                .await?
            }
            None => {
                StatePool::alloc(
                    &mut face,
                    dims,
                    &rm.spec.layer_types,
                    &rm.spec.layer_windows,
                    &plan,
                    cfg.prefill_chunk,
                )
                .await?
            }
        }
    };
    // **Qwen4 的额外状态面**（QSA indexer cache + PLE conv 状态）：
    // 与主 KV/GDN 池同相位挂上 —— 派生真源 = `qwen4_extra_state`，
    // 槽表与 `gdn_slots` 同源（不同源在 `attach_ple_state` 里响亮拒）。
    // Qwen35 走不到这里（downcast 失败 = 不附加）。
    if let Some(q4) = rm
        .model
        .as_any()
        .downcast_ref::<owl_models::layers::qwen4::Qwen4Model>()
    {
        let facts = crate::mem::Qwen4StateFacts {
            hidden: q4.hidden(),
            hc: q4.hc(),
            n_qsa_layers: q4.layers.iter().filter(|l| l.is_full()).count(),
            idx_dim: q4.qsa_indexer_dim(),
            compress: q4.qsa_indexer_compress(),
            budget: q4.qsa_indexer_budget(),
            ple: q4.ple().map(|p| {
                let (k, d, _state_len) = p.conv_geom();
                crate::mem::PleStateFacts {
                    conv_kernel: k,
                    dilation: d,
                }
            }),
        };
        let extra = crate::mem::qwen4_extra_state(
            &facts,
            pool.geom.page,
            pool.geom.gdn_slots,
            cfg.max_context_length_tokens.max(1),
        )?;
        {
            let _scope = face.scoped_ctx(Owner::System, AssetClass::Pool);
            crate::mem::attach_qwen4_state(&mut pool, &mut face, extra).await?;
        }
        // ── **Qwen4 MTP 草稿层的 QSA 资源（1 层）**（2026-12-13 W20 / W2）──
        //
        // 草稿层与主干的 QSA **同一套核**（`Qwen4Qsa::forward`）⇒ 必须备齐
        // `ctx.{kv, qsa_cache, qsa_tables}` 三件；KV 来自 `DraftBank::mtp_kvs`
        // （spec 档已分配），这里补 indexer 侧 cache。indexer cache 与 attention
        // cache 的**页号空间同尺**由 `attach_qsa_mtp` 断言（施工单 §37.5-2）。
        if spec.is_qwen4_mtp() {
            let mtp = q4.mtp.as_ref().ok_or_else(|| {
                owl_iface::contract::ModelError::Msg(
                    "spec.draft=mtp 但模型未建 MTP 头（装载时 build_mtp=false？）".into(),
                )
            })?;
            let ix = mtp.indexer_cfg().ok_or_else(|| {
                owl_iface::contract::ModelError::Msg(
                    "Qwen4 MTP 层没有 QSA indexer（MTP 必须是 QSA 形态）".into(),
                )
            })?;
            if pool.geom.page % ix.compress != 0 {
                return Err(owl_iface::contract::ModelError::Msg(format!(
                    "QSA(mtp): 主块 token 数 {} 不是草稿 compress {} 的整倍",
                    pool.geom.page, ix.compress
                )));
            }
            let gmax = owl_models::layers::qwen4::qsa::paged::gmax_for_ctx(
                cfg.max_context_length_tokens.max(1),
                ix.compress,
                ix.dim,
                ix.budget,
            )
            .map_err(|e| owl_iface::contract::ModelError::Msg(format!("QSA(mtp): {e}")))?;
            let plan = crate::mem::QsaCachePlan {
                n_layers: 1,
                idx_dim: ix.dim,
                states_per_block: pool.geom.page / ix.compress,
                compress: ix.compress,
                ring_size: 8,
                max_seqs: pool.geom.gdn_slots,
                dtype: owl_iface::contract::Dtype::F16,
                gmax,
            };
            let _scope = face.scoped_ctx(Owner::System, AssetClass::Pool);
            pool.attach_qsa_mtp(&mut face, plan).await?;
        }
        // **QSA × KVMem 选择/子集视图 = 拒启**（2026-12-05）。
        // QSA 的 selection 是**全序列逻辑位**，经页表翻物理页；选择层把页表
        // 换成"选中页 ++ 新尾部"的视图页链 ⇒ 逻辑位与物理页错位。宁可拒启，
        // 不赌"恰好没选中被丢弃的块"（eager 的 prefill 侧同款显式 Err）。
        if pool.qsa_layer_caches().is_some()
            && (cfg.knobs.select_decode || cfg.knobs.select_partial)
        {
            return Err(owl_iface::contract::ModelError::Msg(
                "QSA（Qwen4）与 KVMem 选择/子集视图不兼容（selection 指向全序列逻辑位）；                 请关 [knobs] select_decode / select_partial"
                    .into(),
            ));
        }
    }
    phase.mark(&mut face, "pool(KV/GDN 状态)").await;

    // ── **PLE 大表**（Qwen4；`[model] qwen4_ple = true`）──
    // 检查点里的 128 个 shard 已是 F8_E4M3 ⇒ 装载 = 逐 shard 原始字节直拷进
    // pinned host 段（19 GiB；查表核按 UVA 读，零显存）。
    //
    // TP2：rank0 分配 + 灌入，host 地址经 [`PleShare`] 发给 rank1，rank1 只
    // `host_attach`（同进程 UVA；零第二份内存、零第二遍读盘）。两 rank 的后续
    // 执行由 TP 汇合天然同步 ⇒ rank1 读到的是已写完的段。
    let ple = match rm.ple.as_ref() {
        None => None,
        Some(load) => {
            let rank = tp.as_ref().map(|t| t.plan.rank()).unwrap_or(0);
            // mmap 档每 rank 各自映射，不做跨 rank 段协调；pinned 档沿用
            // rank0 分配 → rank1 attach。
            //
            // **GGUF 档不走跨 rank 段协调**（2026-12-17 修）：GGUF 的 PLE 表
            // 内嵌在 gguf 文件里（IQ4_NL 块），`PleTableLoader::load` 的 GGUF
            // 分支**自给自足**（每 rank 自己 open + pinned 副本），根本不消费
            // `attach`/`publish`。旧代码按 `table == Pinned` 无脑等/发 ⇒
            // rank0 早退分支从不 publish，rank1 的 `wait()` 永久挂到 sender
            // drop，报「PLE 段协调:对端在分配前退出」（TP2 实测）。
            let gguf_ple = load.gguf.is_some();
            let (attach, publish) =
                if !gguf_ple && load.table == owl_shared::config::PleTableTier::Pinned {
                    let attach = if rank == 1 {
                        match ple_share.as_mut() {
                            Some(sh) => Some(sh.wait().await?),
                            None => {
                                return Err(owl_iface::contract::ModelError::Msg(
                                    "PLE 表: rank1 缺 PleShare（TP 装配未接）".into(),
                                ))
                            }
                        }
                    } else {
                        None
                    };
                    (attach, if rank == 0 { ple_share.as_ref() } else { None })
                } else {
                    (None, None)
                };
            Some(
                crate::ple::PleRuntime::load(&mut face, load, attach, publish, load.table)
                    .await?,
            )
        }
    };

    // **MTP window 的 v2 依赖门**(2026-10-21):window 只改 draft 读，
    // 但必须走 v2 伪序列（decode T=1 / extend 多行 / chain）；缺
    // `attn_v2_scratch` 或 `verify_attn_v2_scratch` 就会落 full lens
    // 的 chunked 语义，window 表会静默错位 ⇒ boot 拒，不自动回退。
    if spec.mtp_window.active() {
        if pool.attn_v2_scratch().is_none() || pool.verify_attn_v2_scratch().is_none() {
            return Err(owl_iface::contract::ModelError::Msg(
                "[spec] mtp_window > 0 需要 v2 注意力 scratch（attn_v2 + verify_attn_v2）；\
                     当前池缺其一，window 读会落 chunked/full lens 语义 ⇒ 拒启"
                    .into(),
            ));
        }
        let page = pool.geom.page.max(1);
        let sink_eff = spec.mtp_window.sink.div_ceil(page) * page;
        let window_eff = spec.mtp_window.window.div_ceil(page) * page;
        owl_shared::log_info!(
            "boot",
            "MTP window: window={} sink={} min_ctx={} page={} => sink_pages={} window_pages={} (effective sink={} window={})",
            spec.mtp_window.window,
            spec.mtp_window.sink,
            spec.mtp_window.min_ctx,
            page,
            sink_eff / page,
            window_eff / page,
            sink_eff,
            window_eff
        );
    }

    // **臂 = 单源 + 响亮拒**(2026-12-03):profile 显式请求的 decode/verify 臂
    // 若池面不支持,运行期会**静默回落 v2**,而 boot 摘要打印的是**请求值**
    // ⇒ “换臂 A/B” 实际测的是同一个核(本仓已踩:`decode=xqa` 连打两次、
    // top-8 逐值相同)。缺其一 = 拒启;理由由**池**给出(几何契约单源,不重算)。
    {
        use owl_shared::config::{DecodeArm, VerifyArm};
        let attn = &cfg.knobs.env.attn;
        let mut miss: Vec<String> = Vec::new();
        if (matches!(attn.decode_arm, DecodeArm::Xqa) || matches!(attn.verify_arm, VerifyArm::Xqa))
            && !pool.xqa_face()
        {
            miss.push(format!(
                "XQA 面不可用({})",
                pool.xqa_decline().unwrap_or("未构建")
            ));
        }
        if (matches!(attn.decode_arm, DecodeArm::Fi) || matches!(attn.verify_arm, VerifyArm::Fi)) {
            // **f16 池也支持**(2026-12-03 M2):FI 的 f16 臂走 `plan2`(kv_bytes=2)
            // + `plan2` 的图档瓦形状恒定已由 `fi_window_probe`(FI_CUDA_GRAPH=1)
            // 实测;int8 仍走自有核,不进 FI。
            if !matches!(
                env.kv.quant,
                owl_models::env::KvQuant::None | owl_models::env::KvQuant::Fp8E4M3
            ) {
                miss.push(format!(
                    "FI 臂只支持 f16 / fp8-e4m3 池(当前 kv.quant = {:?})",
                    env.kv.quant
                ));
            }
            if !pool.fi_face() {
                miss.push("FI 表件面未构建(需 paged + fi_quant)".to_string());
            }
        }
        if !miss.is_empty() {
            return Err(owl_iface::contract::ModelError::Msg(format!(
                "[kernel] 请求的注意力臂无法成立:{} —— 若不拒,运行期会**静默回落 v2** \
                 而 boot 摘要仍打印请求值(= A/B 假绿)。处置:把 \
                 `[kernel] decode_arm/verify_arm` 改成 \"owlv2\",或把池/几何改成该臂\
                 支持的样子(XQA = fp8 池 + hd256 + page32 + GQA 组 6;FI = fp8 池 + \
                 `fi_plan = \"baked\"` + 图档)。",
                miss.join(" / ")
            )));
        }
    }

    // **锁①:虚拟化档的池容量硬校验**(2026-10-19;响亮拒,不静默落空槽)。
    //
    // 几何一律从**池实况**取(`pool.geom.page`/`pool.geom.nb`),不另算一份。
    //
    // # 下限的算式(为什么乘 N_active)
    //
    // ```text
    // 池页数 ≥ N_active × (select_blocks + sink + recent + chunk/page)
    //          └─ 每个活跃 turn 都要**自己一套**工作集与 chunk 工作区
    // ```
    //
    // `N_active` = `gdn_slots`(并发上限)。**这一项不能省** ——
    // 并发档下每个 turn 各有自己的工作集,池要能同时装下它们。
    // 27B f16 算例(页 = 32 tok = 2 MiB):
    //   select_blocks 32 + sink 2 + recent 4 + chunk 256 ⇒ 每 turn 46 页 = 92 MiB
    //   8 并发 ⇒ 368 页 = 736 MiB ‖ 对照 dense 8 并发 = 8×256 页 = 4 GiB ⇒ 省 5.6×
    // **每 turn 工作集派生**(唯一产地;对外一个 token 数 ⇒ 内部三件)。
    // 位置 = 装配期(页几何已知)、**与虚拟化档无关** —— 诊断档(只跑选择器
    // 读数)也要同一口径,否则配置写了 token 却被静默忽略。
    boot_pool_floor(cfg, &pool, s, plan.pool_tokens)?;
    {
        // **池的落账行**(2026-10-21):算式上限(`[ctx-max] cap`)与真实可服务
        // 上限之间还差一块**未入账固定开销**(CUDA ctx + FI ws + 图 slab + 碎片,
        // 本机实测 ≈1.6 GiB)+ 每 turn 瞬态(34~300 MiB)。本行只报池本身,
        // 经验值留在 profile 档头/bench 卷(216k ✓ / 220k 差 17 MiB / 224k ✗)。
        let pool_mib = (pool.geom.nb as u64 * pool.block_bytes() as u64) >> 20;
        let draft_mib = pool.draft_pool_bytes() as u64 >> 20;
        owl_shared::log_info!(
            "ctx-max",
            "池落账 {} MiB(主池 {} tok × {} 页宽;工作集 {} tok 常驻,Strict 准入) + 草稿池(MTP链/DFlash2 ring) {} MiB",
            pool_mib,
            pool.geom.nb * pool.geom.page,
            pool.geom.page,
            cfg.knobs.workspace_per_req,
            draft_mib
        );
    }
    if let Some(q) = fi_quant {
        owl_shared::log_info!(
            "boot",
            "FlashInfer prefill 面启用(FI 直读主池 kNHD 单池;quant={:?})",
            q
        );
    }

    // 图族总装配(graph_fleet.rs:① 主会话图(warmup+捕获)→
    // ② verify 桶形图 → ③ fold/DFlash2/MTP 族;face 句柄派生
    // vface + extra_faces(pop 消费桶))
    let vface = face.face_clone();
    // E5-M5:fold/propose 桶形图族的 face 句柄(depth × 2)
    let depth_candidates = spec.depth_candidates();
    let dflash_rings = if spec.mode == SpecMode::DFlash2 {
        cfg.knobs.max_batch.max(1)
    } else {
        0
    };
    let m2_slots = if crate::mem::M2_BATCH_VERIFY {
        cfg.knobs.max_batch.max(1)
    } else {
        1
    };
    // Qwen4 内建 MTP：草稿步的桶形图（t = m+1 ∈ 1..=depth+1）。
    // `t = depth+1` 是**满载轮**（verify 全接受）的 extend 行数 ⇒ 桶数跟 depth 走；
    // depth 上限由 `state::QWEN4_MTP_MAX_DEPTH` 钉死（核/图/页链的公共上限）。
    let qwen4_mtp_buckets = if spec.is_qwen4_mtp() && !cfg.knobs.no_graph {
        (spec.depth.max(1) + 1)
            .clamp(3, crate::mem::QWEN4_MTP_MAX_DEPTH + 1)
    } else {
        0
    };
    let extra_faces: Vec<DeviceHandle<D>> =
        (0..fleet_faces(&depth_candidates, dflash_rings, m2_slots, qwen4_mtp_buckets))
            .filter_map(|_| face.face_clone())
            .collect();
    let mut graphs = GraphFleet::assemble(
        face,
        vface,
        extra_faces,
        FleetBoot {
            env,
            tp: tp.clone(),
            dims,
            pool: &pool,
            model: std::sync::Arc::clone(&rm.model),
            rope: rm.rope.clone(),
            spec: &spec,
            tok,
            knobs: &cfg.knobs,
            planned_slab_mb: planned_graph_slab_mb(cfg, &spec),
            // 段角色由调用方给（单卡/TP = Whole；PP 首/末段）。
            role,
        },
        t_run,
    )
    .await?;
    let graphs_mem = graphs.session.face_mut().mem_info().await;
    phase.mark_info("graphs(全部捕获图)", graphs_mem.clone());
    // **捕获后余量门（2026-11-27 立；2026-12-14 归属修正）**：捕获 slab 是
    // **每图一份、长期持有**的固定档（64/128MiB；4 并发档图数 ~52 ⇒ ~3GB），
    // 它与"池外瞬态/碎片"是**同一笔钱** ⇒ 下限**归 `vram_activation_reserve` 管**
    // （用户裁决：不设第二个常数/第二套规范）。
    //
    // 判据：捕获后 free ≥ `vram_activation_reserve`（该旋钮的语义就是"池外还要
    // 留多少"；图 slab 已在这笔预留之外单独计入 `card.reserve`，故这里只比
    // activation 部分）。这样调 `vram_activation_reserve` 一处就能同时改
    // "开池预算扣多少"与"捕获后必须剩多少"，不会再出现两套口径打架。
    //
    // 历史案（该门存在的原因）：`ctx=262144 × max_concurrency=4` 捕获完只剩
    // **4.5MiB**，首请求必 OOM；OOM 走 cudarc `unwrap` 会把 worker 线程打死，
    // 进程变**僵尸**（端口仍听、显存不还、客户端无回执）⇒ 必须响亮拒启。
    let free_floor_bytes: u64 = cfg.knobs.vram_activation_reserve.max(64) << 20;
    if let Ok((free, _total)) = graphs_mem {
        if free < free_floor_bytes {
            return Err(ModelError::Msg(format!(
                "捕获后显存余量 {:.1}MiB < 下限 {}MiB ⇒ 拒绝启动：\
                 图 slab 是每图一份的固定档（本档合计 {}MiB），开池预算只按 \
                 `vram_activation_reserve` 扣；首请求会 OOM 并打死 worker（僵尸进程）。\
                 处置：下调 `runtime.max_context_length` / `max_concurrency`，\
                 或把 `store.vram_activation_reserve` 提高到覆盖图 slab 的量级 \
                 （实测 4 并发档图 slab ≈ 图数 × 64MiB ≈ 3GB）。",
                free as f64 / 1048576.0,
                free_floor_bytes >> 20,
                graphs.slab_bytes() >> 20,
            )));
        }
    }

    // ── 准入预算组装 + 会话/块账房(S3b;§23.3)──
    // 此刻固定面全部落位(权重 + 池 + 图 slab + 表件)⇒ 实测数字齐;
    // 装配失败 = 拒绝启动(A5.1:没有数字的项不许进预算式)。

    boot_post_check(&spec, &graphs, &*rm.model)?;
    let boot_env = env;
    Ok(RankDev {
        role,
        boot: RankBoot {
            vlm: rm.vlm,
            model: rm.model,
            rope: rm.rope,
            spec: rm.spec,
            env: boot_env,
            tp,
            probes: cfg.knobs.probes,
        },
        phase: boot_env.phase,
        spec_rt: spec,
        ple,
        pending_dflash: Vec::new(),
        pending_dflash_tokens: 0,
        draft_cover: crate::spec::DraftCover::default(),
        tower_graphs: VlmTowerGraphs::default(),
        logit_dump: crate::debug::LogitDump::from_cfg(&cfg.knobs.logit_dump),
        pool,
        interp_pool: (boot_env.interp.block_pool_bytes > 0).then(|| {
            owl_models::interpreters::planner::BlockPool::new(boot_env.interp.block_pool_bytes)
        }),
        pending_chunk_arenas: Vec::new(),
        graphs,
    })
}

#[cfg(test)]
mod boot_trim_io_tests {
    use super::*;

    /// engine 的 boot 删除只按 store 名单执行：不在名单的文件一个都不动。
    #[test]
    fn removes_only_planned_files() {
        let dir = std::env::temp_dir().join(format!(
            "owl-boot-trim-io-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::SystemTime::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        std::fs::create_dir_all(&dir).expect("临时目录");
        let a = dir.join("a.bin");
        let b = dir.join("b.bin");
        std::fs::write(&a, b"a").expect("写 a");
        std::fs::write(&b, b"b").expect("写 b");
        let drop: std::collections::BTreeSet<owl_store::ChainHash> =
            std::collections::BTreeSet::from([owl_store::ChainHash::new(1)]);
        let n = remove_planned_files(
            [
                (owl_store::ChainHash::new(1), a.as_path()),
                (owl_store::ChainHash::new(2), b.as_path()),
            ],
            &drop,
        );
        assert_eq!(n, 1);
        assert!(!a.exists(), "计划内文件必须删");
        assert!(b.exists(), "计划外文件绝不能动");
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[cfg(test)]
mod pool_share_tests {
    use super::TpPoolShare;

    /// **池预算交换取 min**（2026-12-13 B1）：TP 交换 free、PP 交换候选 nb，
    /// 两侧拿到的必须是同一个（较小的）值 —— 块号共享的前提。
    #[tokio::test]
    async fn exchange_is_min_on_both_sides() {
        let (mut a, mut b) = TpPoolShare::pair();
        let (ra, rb) = tokio::join!(a.exchange(64), b.exchange(48));
        assert_eq!(ra.expect("a"), 48);
        assert_eq!(rb.expect("b"), 48);
    }
}

/// 从 `alloc_census_report` 的抬头里取"在册合计 MiB"（`… / 合计 23427.4MiB(…`）。
///
/// 为什么用字符串：后端账本唯一的对外形态就是这份人类可读报告（OOM 落盘 / 测试门
/// 同一份事实）。加一条结构化命令只为了拿一个数不值得。解析失败 = `None`
/// （**不静默编数**：宁可打"?"，也不让审计用假值通过）。
fn ledger_total_mib(report: &str) -> Option<f64> {
    let i = report.find("合计 ")? + "合计 ".len();
    let rest = &report[i..];
    let j = rest.find("MiB")?;
    rest[..j].trim().parse::<f64>().ok()
}

// ── 算子族装配参数下发（原 kernels/kernel_cfg.rs）─────────────────────

// **算子族装配参数的下发面**(2026-11-01 分层修正)。
//
// # 为什么不在 `DeviceClient` 上
//
// `DeviceClient` 是**设备能力契约**(执行 / 搬运 / 图 / 流 / 分配)。
// "prefill 用不用 f16 影子""plan 表是否图自携""plan 用不用图档瓦"是
// **算子族的装配参数**,与设备能力无关。摆在 trait 上会带来两宗罪:
//
// 1. **每个后端都得背 flashinfer 的语义** —— 设备抽象层被迫知道某个族的
//    内核长什么样;
// 2. **缺省空实现 = 静默托管** —— 后端没接就悄悄不生效(引擎以为开了、
//    族按缺省跑),正是本仓明令禁止的失败形态。
//
// # 现在的形状
//
// - 配置面归**族自己**:`owl_kernels::family::flashinfer::FlashinferCfg` +
//   `configure()`(整快照,含自洽门;写原子与 C++ 侧 env 一次落)。
// - **写者唯一 = 本模块**(引擎装配期 = 配置持有者),读侧 = 族 runtime。
// - 位置纪律:必须在**任何 plan / 图捕获 / warmup 之前**(`boot_rank` 的 env 感知后)。
//
// 加新的族装配参数时:配置键 → [`EngineKnobs`](crate::EngineKnobs) →
// 本函数 → 族 `configure`,不要回到 trait 上加方法。

/// 把引擎旋钮里的**族装配参数**下发给各族(新的族 `configure` 在此排队)。
pub(crate) fn apply(
    knobs: &EngineKnobs,
    max_context_length_tokens: usize,
    arch: Option<owl_kernels::Arch>,
) -> Result<()> {
    // ── FlashInfer 族 ──
    // 影子容量只在开启时给值:自洽门要求 `prefill_shadow ⇒ cap > 0`
    // (cap = 0 会让首层按 0 预留 ⇒ 开关静默不生效);关时给 0 以免误导。
    let cfg = owl_kernels::family::flashinfer::FlashinferCfg {
        plan_restore: knobs.fi_plan_restore,
        cuda_graph: knobs.fi_cuda_graph,
        prefill_shadow: knobs.prefill_shadow,
        prefill_shadow_cap: if knobs.prefill_shadow {
            max_context_length_tokens
        } else {
            0
        },
        // 40/50 系原生 FP8 MMA：唯一判据 = **运行期 GPU 代际**（非编译 feature）。
        // 这里只负责把引擎的事实投影给族；选核名由 KernelPick 自己按 OpEnv 选。
        fp8_native: matches!(
            arch,
            Some(owl_kernels::Arch::Sm89 | owl_kernels::Arch::Sm120)
        ),
    };
    owl_kernels::family::flashinfer::configure(cfg)
        .map_err(|e| ModelError::Msg(format!("算子族装配参数下发失败(flashinfer): {e}")))?;
    // 响亮留痕:配置面 → 族 的实际落地值(无法从配置键回推的东西就靠这一行;
    // 说是“开了”而实际没开 = 最难查的一类)
    owl_shared::log_info!(
        "kernel_cfg",
        "flashinfer: plan_restore={} cuda_graph={} prefill_shadow={} cap={} fp8_native={}",
        cfg.plan_restore,
        cfg.cuda_graph,
        cfg.prefill_shadow,
        cfg.prefill_shadow_cap,
        cfg.fp8_native
    );
    Ok(())
}
