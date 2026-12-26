//! 请求面词汇:Session / Turn / Step 三层(2026-09-26 用户裁定)。
//!
//! - **Session**（`owl_store::AgentSession` / `SessionTable`）：agent 连续会话
//!   （多轮 prompt）；引擎侧感知 = KV cache 区域 + 会话 token 账；
//! - **Turn**(本模块):用户发来一条新消息(全量 prompt)→ 一个推理
//!   生命周期 —— 提交后入队,引擎推进至产出文本或工具调用;
//! - **Step**:turn 内一次**推理段** —— 模型推理出工具调用 → 客户端
//!   执行 → 结果回传 → 继续推理 = 下一个 step(工具循环轮次)。
//!
//! 引擎内部还有更细的推进单位 —— **调度步**(pump 一次 = 一个采样步
//! 或一个 prefill 块),属实现细节不上层词汇。层级:Session ⊃ Turn ⊃
//! Step ⊃ 调度步。
//!
//! 并发形态：submit 非阻塞入队，pump 按事件点推进；多 turn 可并存 / 合批，
//! 词汇与 API 形状不变。

use std::collections::VecDeque;

use owl_iface::contract::Bytes;

use crate::sampling::SamplerCfg;

mod admission;
mod api;
mod budget;
mod error;
mod ingress;
mod ops;
mod phases;
mod pump;
mod runtime;
mod ttft_gate;

use owl_iface::contract::{DeviceClient, Dtype, ModelError};

use crate::engine::{Engine, TokenizeReply};
use crate::mem::StoreHook;
use crate::sched::{BeginPlan, SchedulerOutput, StepAction};
use crate::utils::{decode_delta, floor_boundary, mfact, mrec, now_ms, safe_end};
use owl_models::layers::qwen35::gdn::GdnBuffers;
use owl_models::module::{FiPrefillCtx, KvBuffers};
use owl_models::TensorOps;

type Result<T> = std::result::Result<T, ModelError>;

pub use budget::{budget_clamp, _MIN_GEN_TOKENS};
pub(crate) use budget::needs_consolidation;
pub(crate) use error::SubmitError;
pub(crate) use ttft_gate::{budget_ms, new_tokens};
pub(crate) use phases::{
    anchor_every, broadcast_vlm_from_peer, first_generation_boundary, prepare_vlm_rank,
};

/// 提交面:一个用户请求(前端一个 turn)
#[derive(Clone, Debug)]
pub struct TurnSpec {
    pub prompt: String,
    /// 生成 token 上限(不含 prompt)
    pub max_new: usize,
    /// OpenAI 兼容 `ignore_eos`:true = 忽略 EOS 强制跑满 `max_new`
    /// (2026-10-13 落地)。**用途 = 测速口径**:decode 吞吐必须在不被
    /// "模型想不想说话"干扰的足量生成上测(词汤 OOD 输入下模型常吐
    /// 2 token 就 EOS → 旧口径读数是伪影,见坑册 §23/§24)
    pub ignore_eos: bool,
}

/// per-turn 采样**覆写**(部分字段;`None` 字段 = 继承引擎 `knobs.sampler`)。
/// 请求未表达的字段保持引擎缺省（不静默丢配置）。
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TurnSampler {
    /// OpenAI `temperature`;0 = 本 turn 贪心
    pub temp: Option<f32>,
    /// OpenAI `top_k`
    pub topk: Option<usize>,
    /// OpenAI `top_p`
    pub topp: Option<f32>,
    /// OpenAI `repetition_penalty`（vLLM 同名同语义；1.0 = 关）
    pub rep: Option<f32>,
    /// OpenAI `frequency_penalty`（vLLM 同名同语义；0.0 = 关）
    pub frequency: Option<f32>,
    /// OpenAI `presence_penalty`（vLLM 同名同语义；0.0 = 关）
    pub presence: Option<f32>,
}

impl TurnSampler {
    /// 全字段缺 = 请求没表达采样意图 ⇒ 完全走引擎缺省
    pub fn is_empty(&self) -> bool {
        self.temp.is_none()
            && self.topk.is_none()
            && self.topp.is_none()
            && self.rep.is_none()
            && self.frequency.is_none()
            && self.presence.is_none()
    }
}

/// 提交面可选项(per-turn;AGT-06:**OpenAI 协议的采样意图逐请求生效**)。
/// 历史教训:这些参数曾被服务面"收下 + 告警但未生效" —— 客户端发来的
/// 采样意图被全局单源静默覆盖,是"模型看起来不听话"的头号制造机。
#[derive(Clone, Debug, Default)]
pub struct TurnOpts {
    /// 忽略 EOS 跑满预算([`TurnSpec::ignore_eos`] 同义;测速口径)
    pub ignore_eos: bool,
    /// 采样覆写(见 [`TurnSampler`])
    pub sampler: Option<TurnSampler>,
    /// 停止串(命中即停,输出截断于该串之前;空 = 不启用)
    pub stop: Vec<String>,
    /// RNG 种子覆写(`None` = turn id 派生;同 turn 重放仍确定)
    pub seed: Option<u64>,
    /// **直接显存地板**(设计卷 §2.4;`None` = 走引擎 `knobs.dense_floor`)。
    ///
    /// 语义 = 对 KVMem 式损失的耐受度:`Strict` = 全量 dense 驻留(禁选择层)。
    /// **本刀只实做 `Strict`** —— 非 `Strict` 在提交边界**响亮拒**(选择层
    /// B 轴未落地,地板语义无从兼现,§23.5)。
    pub dense_floor: Option<owl_store::protocol::TurnFloor>,
    /// **VLM 图像输入**(2026-10-20 视觉接线;2026-10-23 多图):空 = 纯文本
    /// (逐字节旧行为)。**单请求可多图**(按内容序);`VlmImage` 是服务面
    /// 预处理的输出契约;`evict` = 客户端声明「这张图将来可能被删」
    /// (前缀无感删除的唯一触发面)。
    pub images: Vec<TurnImage>,
    /// **VLM 视频输入**（2026-12-15）：空 = 纯文本/纯图像（逐字节旧行为）。
    ///
    /// 协议面 = OpenAI 兼容 `{"type":"video_url","video_url":{"url":…}}`（见
    /// `roadmap.local/2026-12-15-视频输入面-施工单.md` §1 的社区口径）；
    /// 抽帧/像素在服务面做完，引擎只消费 [`VlmVideo`]（grid 的 t = temporal patch 数）。
    pub videos: Vec<TurnVideo>,
}

/// 一张输入图像 + **可删除标记**(前缀无感删除;2026-10-23 用户裁决)。
///
/// 引擎**不自作主张**:只有带标记、且 `[vision] image_evict = true` 的图像段
/// 才会被补 pad 到页对齐并进删除候选;未标记 = 零行为差异。
#[derive(Clone, Debug)]
pub struct TurnImage {
    /// 像素 + 网格(服务面预处理产物)
    pub image: owl_models::vlm::VlmImage,
    /// 客户端标记:将来可能从历史里删掉这张图
    pub evict: bool,
}

/// **一段输入视频**（帧对已经按 `temporal_patch_size` 配好；`grid.0` = temporal patch 数）。
///
/// `evict` 目前**恒 false**：前缀无感删除（`img_evict`）只对单图段实现过，
/// 视频段的删除语义（跨帧段切分 + pad）还没做 ⇒ 调用方给 `evict=true` 会被
/// 提交门响亮拒（不静默降级）。
#[derive(Clone, Debug)]
pub struct TurnVideo {
    pub video: owl_models::vlm::VlmVideo,
    pub evict: bool,
}

impl From<owl_models::vlm::VlmVideo> for TurnVideo {
    fn from(video: owl_models::vlm::VlmVideo) -> Self {
        Self {
            video,
            evict: false,
        }
    }
}

impl From<owl_models::vlm::VlmImage> for TurnImage {
    fn from(image: owl_models::vlm::VlmImage) -> Self {
        Self {
            image,
            evict: false,
        }
    }
}

/// turn 终了原因(OpenAI `finish_reason` 真源)
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FinishReason {
    /// 模型自吐 EOS(自然停)
    Stop,
    /// 触到 max_new 预算(含 ignore_eos 强制跑满)
    Length,
}

/// 步级事件(pump 回吐;前端按此流式渲染)。**每 pump 必得一事件**
/// (Idle = 队列排空;Prefill = prompt 中段状态步),调用方循环 pump
/// 至 Idle 即引擎排空。
#[derive(Clone, Debug)]
pub enum TurnEvent {
    /// 引擎空闲(队列空且无活跃 turn;调用方可安全等待新提交)
    Idle,
    /// prompt 段推进中(块式喂入后 = 一个 chunk 落定;无文本产出)
    Prefill { turn: u64, fed: usize, total: usize },
    /// 采样步产出一个 token(delta = 解码后文本增量;多字节字符跨
    /// token 由全量重解差分兜住)
    ///
    /// `control` = 本步采样 token 是 tokenizer special/added 控制 token。
    /// 严格协议 parser（Qwen4）据此区分真 `<tool_call>` 控制符与普通文本
    /// 里拼出来的同名标记。
    Token {
        turn: u64,
        delta: String,
        control: bool,
    },
    /// turn 终了(text = 生成全文,eos 不入文;finish = 终了原因)
    Completed {
        turn: u64,
        text: String,
        finish: FinishReason,
        /// **单 turn 诊断账**(2026-10-25):TTFT/prefill/decode/spec AL 的
        /// 引擎侧真源。服务面只负责投影到 wire/日志,不自己重新推导。
        stats: TurnStats,
    },
    /// turn 失败(槽/执行错误;槽已释放,队列继续)
    Failed {
        turn: u64,
        /// 错误事实：显示串 + **可选的结构化准入拒绝**（见 [`TurnError`]）
        err: TurnError,
    },
}

/// **准入拒绝**（引擎词表；服务面只做协议映射，不再解析错误串）。
///
/// 2026-11-16 业务下沉 P3。背景：此前服务面按
/// `admission:<code> retry_ms=<n> —— …` **字符串**解析出 429 语义 ——
/// 错误串是人读文本，改一个字就静默改变 HTTP 行为。现在拒绝在**产生点**就是
/// 结构化的；[`Display`] 仍产出同一条旧串（日志与既有断言不变）。
///
/// 词表（引擎唯一产地）：
/// - `no_slot` — 在飞（批位 + 队列）已达上限（submit 边界）；
/// - `no_memory` / `queue_timeout` / `session_busy` — 调度准入判决（排队边界）。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AdmissionReject {
    code: &'static str,
    retry_in_ms: Option<u64>,
    detail: String,
}

impl AdmissionReject {
    pub fn new(code: &'static str, retry_in_ms: Option<u64>, detail: impl Into<String>) -> Self {
        Self {
            code,
            retry_in_ms,
            detail: detail.into(),
        }
    }

    /// 引擎词表码（服务面用它做 `429` 的 `code` 字段）。
    pub fn code(&self) -> &'static str {
        self.code
    }

    /// 引擎给的退避建议（毫秒）；`None` = 未估计。
    pub fn retry_in_ms(&self) -> Option<u64> {
        self.retry_in_ms
    }

    /// 人读明细（不含 `admission:` 前缀与 `retry_ms=` 字段）。
    pub fn detail(&self) -> &str {
        self.detail.as_str()
    }
}

impl std::fmt::Display for AdmissionReject {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "admission:{}", self.code)?;
        if let Some(n) = self.retry_in_ms {
            write!(f, " retry_ms={n}")?;
        }
        if !self.detail.is_empty() {
            if self.retry_in_ms.is_some() {
                write!(f, " —— {}", self.detail)
            } else {
                write!(f, " {}", self.detail)
            }
        } else {
            Ok(())
        }
    }
}

/// **turn 失败信息**：显示串 + 可选结构化拒绝。
///
/// 为什么不直接拿 `String`：服务面要根据“是不是准入拒绝”选 HTTP 语义
/// （429 + `Retry-After` vs 400/500）。把判定放在**产生点**，服务面零解析、
/// 零字符串契约。`Display` 保持旧串不变（日志可读性/既有断言不动）。
#[derive(Clone, Debug)]
pub struct TurnError {
    message: String,
    reject: Option<AdmissionReject>,
}

impl TurnError {
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            reject: None,
        }
    }

    /// 由准入拒绝构造（`message` = 旧串，两者不会再漂）。
    pub fn rejected(reject: AdmissionReject) -> Self {
        Self {
            message: reject.to_string(),
            reject: Some(reject),
        }
    }

    pub fn message(&self) -> &str {
        self.message.as_str()
    }

    pub fn reject(&self) -> Option<&AdmissionReject> {
        self.reject.as_ref()
    }
}

impl std::fmt::Display for TurnError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl From<String> for TurnError {
    fn from(message: String) -> Self {
        Self::new(message)
    }
}

impl From<&str> for TurnError {
    fn from(message: &str) -> Self {
        Self::new(message)
    }
}

/// 单 turn 的诊断账(与 `TurnEvent::Completed` 同源)。
///
/// 时间口径:
/// - `prefill_ms` = `started_ms`(真正起跑)→ 首 token;含首步采样,
///   不含排队/HTTP/模板渲染;
/// - `decode_ms` = 首 token → 终态;`decode_tokens` 不含首 token
///   (首 token 已计入 prefill 的尾部/首步),避免 decode t/s 分母重复。
#[derive(Clone, Copy, Debug, Default)]
pub struct TurnStats {
    pub prefill_ms: u64,
    pub decode_ms: u64,
    pub prompt_tokens: usize,
    pub cached_tokens: usize,
    pub prefill_tokens: usize,
    pub decode_tokens: usize,
    pub spec_rounds: u64,
    pub spec_accepted: u64,
    pub spec_emitted: u64,
}

impl TurnStats {
    /// 未命中前缀的真实 prefill 吞吐(token/s)。
    pub fn prefill_tps(&self) -> f64 {
        if self.prefill_ms == 0 {
            0.0
        } else {
            self.prefill_tokens as f64 * 1000.0 / self.prefill_ms as f64
        }
    }

    /// 首 token 之后的 decode 吞吐(token/s)。
    pub fn decode_tps(&self) -> f64 {
        if self.decode_ms == 0 {
            0.0
        } else {
            self.decode_tokens as f64 * 1000.0 / self.decode_ms as f64
        }
    }

    /// 投机接受长度:每轮平均发射 token 数(含 bonus)。
    pub fn spec_al(&self) -> f64 {
        if self.spec_rounds == 0 {
            0.0
        } else {
            self.spec_emitted as f64 / self.spec_rounds as f64
        }
    }

    /// 投机接受率:accepted drafts / 每轮 depth 的总草稿位。
    /// `depth` 由调用方给(引擎侧 spec 深度),没有轮次时返回 0。
    pub fn spec_accept_rate(&self, depth: usize) -> f64 {
        if self.spec_rounds == 0 || depth == 0 {
            0.0
        } else {
            self.spec_accepted as f64 / (self.spec_rounds as f64 * depth as f64)
        }
    }
}

// ===========================================================================
// turn 运行账：排队 / 活跃 / turn id 发号 / 多 token 事件队列
// ===========================================================================

/// 队列中待跑的 turn(提交面快照)
pub(crate) struct Turn {
    pub(crate) id: u64,
    /// 归属会话(已解析 id;submit 时已按内容身份/显式键建账)
    pub(crate) session_id: u64,
    pub(crate) spec: TurnSpec,
    /// **准入预留的生成预算**（token；2026-11-16 用户裁决）。
    ///
    /// = `min([runtime] max_generation_length, max_context_length − prompt)`：一轮在 submit 时就按
    /// 「上下文 + 本档最大输出长度」把整份空间预留住（在跑者不被新人挤占）。
    /// `spec.max_new` 仍是**实际**生成上限（≤ 本值；请求要多少给多少）。
    pub(crate) reserve_new: usize,
    pub(crate) prompt_ids: Vec<u32>,
    /// **可删图前的硬快照点**（token offset；2026-11-13）。
    ///
    /// 与 `msg_snaps` 分开：锚点必须**无条件切块**（不受引擎最小步长
    /// `SNAP_MSG_MIN_SPAN` 节流），否则删除发生时拿不到“图前前缀”的 GDN 态。
    pub(crate) evict_snaps: Vec<usize>,
    /// 本轮 prompt 的图像段(含 pad;本轮坐标)—— 收口写回会话账
    pub(crate) img_spans: Vec<crate::vision::ImgSpan>,
    /// 本轮 prompt 的 pad 区间(升序;与 `img_spans` 同一次写回)
    pub(crate) img_pads: Vec<(usize, usize)>,
    /// **本轮 prompt 的逐 token 绝对 m-RoPE 位置**(与 `prompt_ids` 等长;
    /// leave-gap 时含位置洞)。
    pub(crate) positions: Vec<crate::vision::Pos3>,
    /// 本轮位置是否已离开紧凑坐标(leave-gap 删除后 true;缓存/投机门用)。
    pub(crate) positions_gap: bool,
    /// **前缀无感删除命中**(本轮识别到的删除;`None` = 普通 turn)
    pub(crate) deletion: Option<crate::vision::DeletionPlan>,
    /// per-turn 可选项(AGT-06)
    pub(crate) opts: TurnOpts,
    /// 提交时前缀命中量(usage `cached_tokens` 真源;AGT-12)
    pub(crate) cached: usize,
    /// **设备驻留的前缀命中量**（仅准入预算用；Host/Disk 命中还需回灌占槽，不能省预留）
    pub(crate) resident_cached: usize,
    /// **提交时刻**(单调毫秒;排队时长/`/debug/vram → queued[]` 的真源)
    pub(crate) submitted_ms: u64,
    /// 与当前会话 token 账的公共前缀 token 数（保护面事实）。
    pub(crate) session_common_tokens: usize,
    /// 删图轮保护面预计算：leave-gap 真正会复用的旧链身份。
    pub(crate) protect_leave_gap_chains: Vec<owl_store::ChainHash>,
    /// 删图轮保护面预计算：GDN 恢复点快照。
    pub(crate) protect_leave_gap_snap: Option<owl_store::SnapKey>,
    /// 按页折叠后的块内容指纹。
    pub(crate) tags: Vec<owl_store::protocol::BlockTag>,
    /// 排队快照布局点。
    pub(crate) msg_snaps: Vec<usize>,
    /// 与布局点同序的角色。
    pub(crate) msg_snap_roles: Vec<owl_store::protocol::SnapRole>,
    /// 与布局点同序的键。
    pub(crate) msg_snap_keys: Vec<Option<owl_store::SnapKey>>,
}

/// 活跃 turn(占用执行位的完整运行态)
pub(crate) struct ActiveTurn {
    pub(crate) id: u64,
    pub(crate) session_id: u64,
    /// **GDN 行号(S2b:turn 域资源)** —— turn 起从 `StateStore::borrow_row()`
    /// 借(`Owner::Turn(id)`),终了归还(`return_row`);跨 turn 的状态连续性由**边界快照**承担
    /// (§25.2),不再靠"会话钉一行"。idle 会话因此对设备**零占用**。
    pub(crate) gdn_slot: usize,
    pub(crate) prompt_ids: Vec<u32>,
    /// **DFlash2 文本影子序列**（2026-11-29）：图片/pad/vision 边界剔除后的
    /// 文本 token；草稿只按这条序列的紧凑 position 编解码。
    pub(crate) draft_text_ids: Vec<u32>,
    /// 原 prompt 下标 → 紧凑文本 position（长度 = prompt + 1）。
    pub(crate) draft_text_prefix: Vec<usize>,
    /// **可删图前的硬快照点**（token offset；2026-11-13；见 `Turn::evict_snaps`）
    pub(crate) evict_snaps: Vec<usize>,
    /// 实际生成上限（`spec.max_new` 的落地值）
    pub(crate) max_new: usize,
    /// 准入预留的生成预算（见 [`Turn::reserve_new`]）
    pub(crate) reserve_new: usize,
    /// **本轮 prompt 的逐 token 绝对位置**(与 `prompt_ids` 等长;prefill
    /// 的 `pos` 槽与 VLM cos/sin 都从这里切)。
    pub(crate) positions: Vec<crate::vision::Pos3>,
    /// **下一枚生成 token 的绝对 rope 位置**(leave-gap 的核心;
    /// 非 leave-gap 时恒等于 token 下标 + VLM delta)。
    pub(crate) next_rope_pos: i32,
    /// 本轮位置账含洞(leave-gap 删除后);spec/跨会话缓存暂时关闭。
    pub(crate) rope_gap: bool,
    /// 忽略 EOS 跑满预算(TurnSpec 透传;测速口径)
    pub(crate) ignore_eos: bool,
    /// **起跑时刻**（墙钟 EWMA 用；`start_one` 写）
    pub(crate) started_ms: u64,
    /// 本 turn 采样参数(AGT-06;**提交时已与 knobs 合并**,见 scheduler)
    pub(crate) sampler: SamplerCfg,
    /// 本 turn 是否走采样路径(temp=0 或 flavor greedy 档 = 否)
    pub(crate) sampler_on: bool,
    /// 重复检测上次检查时的 `out.len()`（每 256 token 查一次）。
    pub(crate) repeat_checked: usize,
    /// 已触发的重复采样提升次数（最多 2 次；0 = 尚未触发）。
    pub(crate) repeat_boosts: u8,
    /// 两次采样提升后仍判重复 ⇒ 下一次发射即按 Length 收尾（防无限复读）。
    pub(crate) repeat_stop: bool,
    /// 停止串(AGT-06;空 = 不启用)
    pub(crate) stop: Vec<String>,
    /// 已发射文本字节数(`decoded` 为全量;stop 回吐 holdback 用)
    pub(crate) emitted: usize,
    /// stop 命中位置(字节偏移;终了时据此截断 `Completed.text`)
    pub(crate) trim_text_to: Option<usize>,
    /// RNG 种子覆写(AGT-06 `seed`;None = turn id 派生)
    pub(crate) seed: Option<u64>,
    /// 本 turn **起始 fed**(= 真实前缀命中量:会话守卫命中或块级前缀
    /// 缓存命中;AGT-12 `cached_tokens` 真源 —— 后者在 submit 时尚未
    /// 决定,只有 begin 定相后才知)
    pub(crate) cached_start: usize,
    /// 首 token 的墙钟毫秒(`now_ms()`;`None` = 还没产出 token)。
    pub(crate) first_token_ms: Option<u64>,
    /// **首 token 期限**（起跑时按新增 token 估；见 `crate::ttft_gate`）。
    /// 到点仍无 `first_token_ms` ⇒ 按 `[runtime] ttft_on_expire` 处置
    /// （stop 强停 / warn 仅告警 / ignore 静默继续）。
    pub(crate) ttft_budget_ms: u64,
    /// **已对本次超期打过 WARN**（`warn` 档只打一次，避免泵每拍刷屏）。
    pub(crate) ttft_warned: bool,
    pub(crate) out: Vec<u32>,
    /// KV/prompt 推进指针(turn 起点由内容树命中面/历史决定 = 增量 prefill)
    pub(crate) fed: usize,
    pub(crate) decoded: String,
    /// **VLM 图像输入 + 备料**(空/None = 纯文本)
    pub(crate) images: Vec<TurnImage>,
    /// **VLM 视频输入**（2026-12-15；帧对已配好，`grid.0` = temporal patch 数）
    pub(crate) videos: Vec<TurnVideo>,
    /// 本轮 prompt 里各图像段(含 pad;**本轮坐标**)—— turn 收口写回会话账,
    /// 下一轮的删除识别就用它(未标记的段也记,便于诊断;只有 `evict` 能吸收)
    pub(crate) img_spans: Vec<crate::vision::ImgSpan>,
    /// 本轮 prompt 的 pad 区间(收口与 `img_spans` 一起写回)
    pub(crate) img_pads: Vec<(usize, usize)>,
    /// 活跃快照布局点。
    pub(crate) msg_snaps: Vec<usize>,
    /// 与布局点同序的角色。
    pub(crate) msg_snap_roles: Vec<owl_store::protocol::SnapRole>,
    /// 与布局点同序的键。
    pub(crate) msg_snap_keys: Vec<Option<owl_store::SnapKey>>,
    /// 本 turn 最新边界快照。
    pub(crate) last_snap: Option<owl_store::SnapKey>,
    /// 最新边界快照 offset。
    pub(crate) last_snap_at: Option<usize>,
    /// 本 turn 起跑复用锚点快照。
    pub(crate) reuse_snap: Option<owl_store::SnapKey>,
    /// 复用锚点 offset。
    pub(crate) reuse_snap_at: Option<usize>,
    /// rank0 / rank1 的 VLM 备料(TP2 各备一份;merged 是本 rank 设备块)
    pub(crate) vlm: Option<crate::vision::VlmPrepared>,
    pub(crate) vlm_peer: Option<crate::vision::VlmPrepared>,
    /// spec 轮机器状态(**turn 生命周期**:随 ActiveTurn 创建、随 turn
    /// 终了销毁)。历史教训:这七件曾寄存引擎级,跨 turn 残留 ——
    /// spec_snap_valid 残留 true = 新 turn 用上 turn 快照折叠(GDN 污染,
    /// AL 2.97→0.49);B4 降级三态残留 = 下 turn 带病起步。生命周期卡对
    /// 后此类跨 turn 污染结构性消失(2026-10-10)。
    pub(crate) spec: TurnSpecState,
}

impl ActiveTurn {
    /// 下一枚生成 token 在**文本影子序列**里的紧凑 position。
    /// 生成 token 全是文本；图片只在 prompt 里，不进入 draft。
    pub(crate) fn draft_text_pos(&self) -> usize {
        // `out.last()` 是当前 anchor；它的位置 = 文本前缀长 + 已发射数 - 1。
        // 首 token 时 out.len()=1 ⇒ pos = text_len；不能写成 +out.len()（多 1）。
        self.draft_text_ids.len() + self.out.len().saturating_sub(1)
    }
}

/// turn 域 spec 状态(生命周期 = ActiveTurn;见上)
#[derive(Default)]
pub(crate) struct TurnSpecState {
    /// spec 快照有效性(轮首拍;fold 后失效重拍;全接受轮保持)
    pub(crate) spec_snap_valid: bool,
    /// 已 propose 草稿(host 账;轮末产出轮首消费)
    pub(crate) spec_drafts_host: Option<Vec<u32>>,
    /// 与 `spec_drafts_host` 同轮的 proposal q（DFlash2 采样档）。
    pub(crate) spec_q_host: Option<crate::spec::DraftQ>,
    /// **边际探针**（`[probes] dflash_probe`）：本轮 propose 合并后的逐位置
    /// 边际表（`[depth,16]` 值 ‖ id）—— 只作"目标选中的 token 在草稿边际里
    /// 排第几"的名次统计，量产面不读。
    pub(crate) probe_vals: Vec<f32>,
    pub(crate) probe_cand: Vec<u32>,
    /// 设备端全局惩罚的宿主账本缓存（prompt/out → 位图/计数，逐轮增量）。
    pub(crate) penalty: crate::sampling::PenaltyCache,
    /// 本 turn 的 spec 轮数 / 接受草稿数 / 发射 token 数(诊断账)。
    pub(crate) spec_rounds: u64,
    pub(crate) spec_accepted: u64,
    pub(crate) spec_emitted: u64,
    /// **上一个 token 的发射时刻**（M5-d；ITL 锚点的唯一状态）。
    ///
    /// 为什么按 turn 存：投机轮里 token 是**突发**出的 —— 同轮内相邻 token 间隔是
    /// µs 级，跨轮才是"一轮时长"级。这两个群体必须分开统计（混在一起 p50 没有意义），
    /// 而"跨轮"那一刀要跨 `execute_spec_round` 调用 ⇒ 状态得落在 turn 上。
    pub(crate) last_emit_at: Option<std::time::Instant>,
    /// prefill 末行 hidden(首轮 propose 的 anchor_hidden;消费后置 None)
    pub(crate) spec_seed_hidden: Option<Bytes>,
    /// 自适应 depth:本 turn 已观察的 spec 轮数/产出 token 数（滚动账；
    /// 只服务 MTP adaptive）。
    pub(crate) adaptive_rounds: u32,
    pub(crate) adaptive_tokens: u32,
    /// 自适应 depth:已决定降档（只降不升，避免抖动）。
    pub(crate) adaptive_downshift: bool,
    /// 连续低于门的观察窗数（2 窗才降，避免 16k 冷启动瞬态误切）。
    pub(crate) adaptive_low_windows: u8,
    /// 浅档**饱和**的连续观察窗数（P1-⑤ 升档方向；2 窗才升）。
    pub(crate) adaptive_full_windows: u8,
    /// 当前观察窗内**吃满 `depth_min`** 的轮数（升档判据的分子）。
    pub(crate) adaptive_full_rounds: u32,
}

/// turn 运行账(组合叶;Engine 持有)。字段 pub(crate) 供
/// scheduler/exec 直读,turn 生命周期方法收拢在此。
pub struct TurnLedger {
    /// 待跑队列(pump 逐个取首)
    pub(crate) queue: VecDeque<Turn>,
    /// 活跃 turn 集(B5.1:多活跃;长度 ≤ `knobs.max_batch`)。
    /// **单一阵列** —— 单 turn 路径经 [`Self::executing`] 选择器读取
    /// (调度每步设定),不存在第二份“主 turn”账。
    pub(crate) active: Vec<ActiveTurn>,
    /// **本步执行选择器**(调度面每步设置;`None` = 批动作或空闲)。
    /// 单 turn 执行码(草稿/验实/快照…)经 `active()/active_mut()` 读它 ——
    /// 多活跃时未选定 = 显式错误,不许猜。
    pub(crate) executing: Option<u64>,
    /// turn id 发号器(进程内单调)
    pub(crate) next_id: u64,
    /// 多 token 轮的事件队列(pump 逐个出;SpecRound 一轮 m+1 token)
    pub(crate) pending_events: VecDeque<TurnEvent>,
    /// **准入等待**(§23.4 `Queue` 姿态):(turn, 起始时刻)。
    ///
    /// 单线程无定时器 ⇒ 重判时机 = **下一次 pump**(通常由"活跃 turn 终了"
    /// 或新提交驱动);超 `max_wait_ms` 即拒。这一限制已写进设计卷 §23.4。
    pub(crate) admit_wait: Option<(u64, std::time::Instant)>,
    /// 最近终了 turn 的 prompt token 数(诊断/无卡门校准;不参与语义)。
    pub(crate) last_prompt_len: Option<usize>,
    /// **相位状态机**(时间片节奏 = `sched_policy::SLICE_EVERY` 内核常数；
    /// round-robin 游标也在这里，不再有第二份 `turns.rr`)
    pub(crate) phase: crate::sched::PhaseSched,
    /// **准入状态机**(容量/会话/退避;起 turn 前唯一放行口)
    /// turn 墙钟 EWMA（毫秒；`Retry-After` 估算用）
    pub(crate) turn_ms_ewma: f64,
    /// **排队时长直方图**：`<50ms / <200ms / <1s / <5s / ≥5s`
    pub(crate) wait_hist: [u64; 5],
    /// **拒绝分桶**（会话 → 码 → 次数；只记最近 64 个会话）
    pub(crate) reject_stats: std::collections::BTreeMap<(u64, String), u64>,
}

/// 一个到期的首 token 门（服务面日志 / 强停用）。
pub(crate) struct TtftExpired {
    pub(crate) turn: u64,
    pub(crate) waited_ms: u64,
    pub(crate) budget_ms: u64,
    pub(crate) new_tokens: usize,
    pub(crate) prompt_tokens: usize,
    pub(crate) cached_tokens: usize,
    /// 本 turn 是否已打过 TTFT WARN（`warn` 档去重）。
    pub(crate) warned: bool,
}

impl TurnLedger {
    /// **首 token 超期清单**：`first_token_ms == None` 且实等 > 预算。
    ///
    /// 这是纯查询（不碰设备/账）：调用方（泵循环）负责日志 + `cancel_turn`。
    pub(crate) fn ttft_expired(&self, now_ms: u64) -> Vec<TtftExpired> {
        self.active
            .iter()
            .filter(|a| a.first_token_ms.is_none())
            .filter_map(|a| {
                let waited_ms = now_ms.saturating_sub(a.started_ms);
                if waited_ms <= a.ttft_budget_ms {
                    return None;
                }
                Some(TtftExpired {
                    turn: a.id,
                    waited_ms,
                    budget_ms: a.ttft_budget_ms,
                    new_tokens: crate::sched::turn::new_tokens(a.prompt_ids.len(), a.cached_start),
                    prompt_tokens: a.prompt_ids.len(),
                    cached_tokens: a.cached_start,
                    warned: a.ttft_warned,
                })
            })
            .collect()
    }

    /// **标记本 turn 的 TTFT WARN 已发出**（`warn` 档去重；纯账）。
    /// 返回 `false` = turn 已不在活跃集（正常终态/取消）。
    pub(crate) fn mark_ttft_warned(&mut self, turn: u64) -> bool {
        let Some(a) = self.active.iter_mut().find(|a| a.id == turn) else {
            return false;
        };
        a.ttft_warned = true;
        true
    }

    /// 活跃 turn 的资产归属事实（Store 保护/回收策略输入）。
    pub(crate) fn active_asset_facts(
        &self,
    ) -> Vec<owl_store::protocol::ActiveTurnAssetFacts<'_>> {
        self.active
            .iter()
            .map(|a| owl_store::protocol::ActiveTurnAssetFacts {
                turn: a.id,
                session: a.session_id,
                msg_snap_keys: &a.msg_snap_keys,
                last_snap: a.last_snap,
                reuse_snap: a.reuse_snap,
            })
            .collect()
    }

    /// 排队 turn 的资产归属事实（Store 保护/回收策略输入）。
    pub(crate) fn queued_asset_facts(
        &self,
    ) -> Vec<owl_store::protocol::QueuedTurnAssetFacts<'_>> {
        self.queue
            .iter()
            .map(|t| owl_store::protocol::QueuedTurnAssetFacts {
                turn: t.id,
                session: t.session_id,
                prompt_ids: &t.prompt_ids,
                session_common_tokens: t.session_common_tokens,
                protect_leave_gap_chains: &t.protect_leave_gap_chains,
                protect_leave_gap_snap: t.protect_leave_gap_snap,
                tags: &t.tags,
                positions_gap: t.positions_gap,
                deletion_first_a: t.deletion.as_ref().and_then(|p| p.first()).map(|f| f.a),
                deletion_ranges: t
                    .deletion
                    .as_ref()
                    .map(|p| p.ranges.as_slice())
                    .unwrap_or(&[]),
                msg_snap_keys: &t.msg_snap_keys,
            })
            .collect()
    }

    pub(crate) fn active_sessions(&self) -> Vec<u64> {
        self.active.iter().map(|a| a.session_id).collect()
    }

    pub(crate) fn queued_sessions(&self) -> Vec<u64> {
        self.queue.iter().map(|t| t.session_id).collect()
    }

    pub(crate) fn active_mut_by_id(&mut self, id: u64) -> Option<&mut ActiveTurn> {
        self.active.iter_mut().find(|a| a.id == id)
    }

    pub(crate) fn queued_mut_by_id(&mut self, id: u64) -> Option<&mut Turn> {
        self.queue.iter_mut().find(|t| t.id == id)
    }

    pub(crate) fn active_snap_points(&self, turn: u64) -> Option<&[usize]> {
        self.active_by_id(turn).map(|a| a.msg_snaps.as_slice())
    }

    pub(crate) fn active_snap_role(&self, turn: u64, at: usize) -> Option<owl_store::protocol::SnapRole> {
        let a = self.active_by_id(turn)?;
        let i = a.msg_snaps.binary_search(&at).ok()?;
        a.msg_snap_roles.get(i).copied()
    }

    pub(crate) fn active_last_snap(&self, turn: u64) -> Option<(usize, owl_store::SnapKey)> {
        let a = self.active_by_id(turn)?;
        a.last_snap_at.zip(a.last_snap)
    }

    pub(crate) fn note_active_snap_point(&mut self, turn: u64, at: usize) -> bool {
        if at == 0 {
            return true;
        }
        let Some(a) = self.active_mut_by_id(turn) else {
            return false;
        };
        if let Err(pos) = a.msg_snaps.binary_search(&at) {
            a.msg_snaps.insert(pos, at);
            a.msg_snap_roles.insert(pos, owl_store::protocol::SnapRole::Tail);
            a.msg_snap_keys.insert(pos, None);
        }
        true
    }

    pub(crate) fn note_active_snap_key(
        &mut self,
        turn: u64,
        at: usize,
        key: owl_store::SnapKey,
    ) -> bool {
        let Some(a) = self.active_mut_by_id(turn) else {
            return false;
        };
        if let Ok(i) = a.msg_snaps.binary_search(&at) {
            a.msg_snap_keys[i] = Some(key);
        }
        true
    }

    pub(crate) fn note_active_last_snap(
        &mut self,
        turn: u64,
        key: owl_store::SnapKey,
        at: usize,
    ) -> bool {
        let Some(a) = self.active_mut_by_id(turn) else {
            return false;
        };
        a.last_snap = Some(key);
        a.last_snap_at = Some(at);
        true
    }

    pub(crate) fn clear_active_last_snap(&mut self, turn: u64) -> bool {
        let Some(a) = self.active_mut_by_id(turn) else {
            return false;
        };
        a.last_snap = None;
        a.last_snap_at = None;
        true
    }

    pub(crate) fn commit_active_snap_layout(
        &mut self,
        turn: u64,
        points: &[usize],
        roles: &[owl_store::protocol::SnapRole],
        keys: &[Option<owl_store::SnapKey>],
        last_snap: Option<owl_store::SnapKey>,
        last_snap_at: Option<usize>,
    ) -> bool {
        let Some(a) = self.active_mut_by_id(turn) else {
            return false;
        };
        a.msg_snaps = points.to_vec();
        a.msg_snap_roles = roles.to_vec();
        a.msg_snap_keys = keys.to_vec();
        a.last_snap = last_snap;
        a.last_snap_at = last_snap_at;
        true
    }

    /// **活跃 turn**(显式 `Result`;2026-10-17 用户裁决:引擎内部不变量失守
    /// **不许 panic** —— 一路上抛到泵循环,由它打印 + 丢 turn + 优雅关停)。
    ///
    /// 判据:调用点若在"必然有活跃 turn"的相位之外被触发(或相位判定漂移),
    /// 这里给出**可打印、可归因**的错误,而不是把引擎线程打死。
    pub(crate) fn active(
        &self,
    ) -> std::result::Result<&ActiveTurn, owl_iface::contract::ModelError> {
        if let Some(id) = self.executing {
            return self.active.iter().find(|a| a.id == id).ok_or_else(|| {
                owl_iface::contract::ModelError::EngineInvariant {
                    what: format!("执行 turn {id} 不在活跃集(选择器漂移)"),
                }
            });
        }
        if self.active.len() == 1 {
            return Ok(&self.active[0]);
        }
        Err(owl_iface::contract::ModelError::EngineInvariant {
            what: format!(
                "无执行 turn 选择(活跃 {} 个):单 turn 调用点落在批相位",
                self.active.len()
            ),
        })
    }

    /// 同上(可变)。
    pub(crate) fn active_mut(
        &mut self,
    ) -> std::result::Result<&mut ActiveTurn, owl_iface::contract::ModelError> {
        let id = self
            .executing
            .or_else(|| (self.active.len() == 1).then(|| self.active[0].id));
        match id {
            Some(id) => self.active.iter_mut().find(|a| a.id == id).ok_or_else(|| {
                owl_iface::contract::ModelError::EngineInvariant {
                    what: format!("执行 turn {id} 不在活跃集(选择器漂移)"),
                }
            }),
            None => Err(owl_iface::contract::ModelError::EngineInvariant {
                what: format!(
                    "无执行 turn 选择(活跃 {} 个):单 turn 调用点落在批相位",
                    self.active.len()
                ),
            }),
        }
    }

    /// 设定本步执行 turn(调度面单源;批动作 = `None`)。
    pub(crate) fn select(&mut self, turn: Option<u64>) {
        self.executing = turn;
    }

    /// 活跃集迭代(批调度面)。
    pub(crate) fn actives(&self) -> impl Iterator<Item = &ActiveTurn> {
        self.active.iter()
    }

    /// 按 id 取活跃 turn(批执行面;不依赖执行选择器)。
    pub(crate) fn active_by_id(&self, id: u64) -> Option<&ActiveTurn> {
        self.active.iter().find(|a| a.id == id)
    }

    /// **并发 spec 的快照失效**：`DraftBank` 只有一份 spec GDN 回滚缓冲，
    /// 任一 turn 重新拍摄都会覆盖它。多 turn 交错时，其他 turn 原先的
    /// `spec_snap_valid=true` 会指向别人的 GDN 态 —— 部分接受后的回滚
    /// 恢复出错值，后续 verify 与草稿错位（实测两路 115k：一路 AL 1.63，
    /// 一路全 mask、AL 1.00）。拍摄前把其他活跃 turn 标脏，强制它们下轮
    /// 重新拍摄；单 turn 路径零变化。
    ///
    /// 返回被标脏的 turn 数（诊断/测试可断言）。
    pub(crate) fn invalidate_spec_snaps_except(&mut self, keep: u64) -> usize {
        let mut n = 0;
        for a in &mut self.active {
            if a.id != keep && a.spec.spec_snap_valid {
                a.spec.spec_snap_valid = false;
                n += 1;
            }
        }
        n
    }

    /// **移除活跃 turn**(终局;执行选择器一并清理)。
    pub(crate) fn take_active(&mut self, id: u64) -> Option<ActiveTurn> {
        let pos = self.active.iter().position(|a| a.id == id)?;
        let act = self.active.remove(pos);
        if self.executing == Some(id) {
            self.executing = None;
        }
        Some(act)
    }

    /// 移除“本步执行 turn”(终局路径;`executing` 优先,否则取活跃首)。
    /// ⚠ 仅用于**终局清理**(abandon/complete);单 turn 语义仍走 `active()`
    /// (多活跃未选定 = 显式错误)。
    pub(crate) fn take_exec(&mut self) -> Option<ActiveTurn> {
        let id = self
            .executing
            .or_else(|| self.active.first().map(|a| a.id))?;
        self.take_active(id)
    }

    pub(crate) fn new() -> Self {
        Self {
            queue: VecDeque::new(),
            active: Vec::new(),
            executing: None,
            next_id: 1,
            pending_events: VecDeque::new(),
            admit_wait: None,
            last_prompt_len: None,
            phase: crate::sched::PhaseSched::new(),
            turn_ms_ewma: 0.0,
            wait_hist: [0; 5],
            reject_stats: std::collections::BTreeMap::new(),
        }
    }

    /// 排队时长桶（0..=4；纯函数，单测直接调）
    pub fn wait_bucket(ms: u64) -> usize {
        match ms {
            0..=49 => 0,
            50..=199 => 1,
            200..=999 => 2,
            1_000..=4_999 => 3,
            _ => 4,
        }
    }

    /// 记一次"排队 → 起跑"的等待（`start_one` 里调）
    pub(crate) fn note_wait(&mut self, waited_ms: u64) {
        self.wait_hist[Self::wait_bucket(waited_ms)] += 1;
    }

    /// 记一次拒绝（按会话 + 码；超 64 会话做一次裁剪 —— 有界）
    pub(crate) fn note_reject(&mut self, session: u64, code: &str) {
        *self
            .reject_stats
            .entry((session, code.to_string()))
            .or_insert(0) += 1;
        if self.reject_stats.len() > 256 {
            // 保留最近的：按 (session, code) 字典序截断（确定性）
            let keep: Vec<_> = self.reject_stats.keys().rev().take(128).cloned().collect();
            self.reject_stats.retain(|k, _| keep.contains(k));
        }
    }

    /// 记一次 turn 终了（墙钟 EWMA；`started_ms` 由 `ActiveTurn` 带）
    pub(crate) fn note_turn_ms(&mut self, ms: u64) {
        let x = ms as f64;
        self.turn_ms_ewma = if self.turn_ms_ewma <= 0.0 {
            x
        } else {
            // α = 0.2：对首值快速收敛，长跑平滑
            self.turn_ms_ewma * 0.8 + x * 0.2
        };
    }

    /// **新来者的预计等待**（毫秒）：`EWMA × 需要几波`。
    ///
    /// 波数 = `ceil((队列 + 1) / max_batch)`（含自己）；EWMA 未测 = 用 2s 保守值。
    /// 上限 30s（客户端退避不该被估成分钟级）。
    pub fn eta_ms(&self, max_batch: usize, queue_len: usize) -> u64 {
        let per = if self.turn_ms_ewma > 0.0 {
            self.turn_ms_ewma
        } else {
            2000.0
        };
        let waves = ((queue_len + 1) as f64 / max_batch.max(1) as f64)
            .ceil()
            .max(1.0);
        ((per * waves) as u64).clamp(500, 30_000)
    }

    /// 号 +1
    pub(crate) fn alloc_id(&mut self) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    /// 活跃 turn 域 spec 状态。
    ///
    /// **显式 Result**(2026-10-17 用户裁决):无活跃 turn = 调用序错误,但**不许
    /// panic** —— 一路上抛到泵循环(打印 + 丢 turn + `shutdown.graceful()`)。
    pub(crate) fn tspec(
        &mut self,
    ) -> std::result::Result<&mut TurnSpecState, owl_iface::contract::ModelError> {
        self.active_mut().map(|a| &mut a.spec)
    }

    /// 只读版(同上)。
    pub(crate) fn tspec_ref(
        &self,
    ) -> std::result::Result<&TurnSpecState, owl_iface::contract::ModelError> {
        self.active().map(|a| &a.spec)
    }

    /// 排队中的 turn(按 id;usage 真账取用面)
    pub(crate) fn queued(&self, turn: u64) -> Option<&Turn> {
        self.queue.iter().find(|t| t.id == turn)
    }

    /// 活跃 turn(按 id 过滤)
    pub(crate) fn active_of(&self, turn: u64) -> Option<&ActiveTurn> {
        self.active.iter().find(|a| a.id == turn)
    }
}
