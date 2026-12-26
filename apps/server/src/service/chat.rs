//! OpenAI 兼容面(chat completions;**agent 服务面专项 §3 契约**)。
//!
//! 会话映射(引擎 S0 接线):OpenAI 协议无状态、客户端全量重发历史 ——
//! 与引擎会话模型(全量 prompt + 前缀增量)天然同构。请求扩展字段
//! `"session"`(任意字符串)为会话键:同键跨请求 = 引擎侧同一会话。
//!
//! 模块布局:§1 协议数据 + 校验(不静默丢弃)/ §2 JSON 构造 /
//! §3 三通道事件流消费(思考 / 正文 / 工具调用)。
//!
//! **旧 `render_prompt` 已退役**(§4.3 渲染对称律 R2):prompt 一律经
//! [`ChatTpl`] 从模型快照 `chat_template.jinja` 渲染 —— 手写模板串
//! = 前缀复用零命中的根因。
//!
//! 挂账(M-C):取消/abort 的上游用法(`EngineReq::Abort` 已就位,pi 侧
//! 断流由引擎泵循环自动弃置)。

use std::sync::Arc;

use serde::Deserialize;
use serde_json::{json, Value};
use tokio::sync::mpsc;

use crate::agent_trace::{AgentTrace, OutcomeFacts, ReqFacts, TurnLedger, UsageFacts};
use crate::chat_tpl::{ChatTpl, RenderArgs};
use crate::config::AgentCfg;
use crate::http;
use crate::toolcall::{raw_for_log, Chan, ChannelParser, Item, ToolSchemas};
use owl_engine::{EngineClient, StreamEvent, TurnEvent, TurnOpts};

// ============================================================================
// §1 协议数据与校验
pub(crate) use crate::domain::openai::*;

/// chat completions:提交引擎 → 首笔 Accepted/Rejected → 三通道折叠循环。
/// **服务面并发位的准入失败**（N7）。
///
/// `no_slot` / `queue_timeout` 与引擎的准入码保持同名；服务面只负责在
/// **提交前**把“第三路无界等”收成明确的 429。
#[derive(Clone, Debug, PartialEq, Eq)]
enum GateReject {
    /// `admission_on_full = reject`：并发位满，立即拒绝。
    NoSlot,
    /// `admission_on_full = queue:<ms>`：等到预算耗尽仍未拿到位。
    QueueTimeout { waited_ms: u64 },
    /// 服务面正在收摊（信号量关闭）。
    Closed,
}

/// **取一个 turn 位**（N7；`admission_on_full` 的唯一服务面语义）。
///
/// - `None` = `reject`：`try_acquire`，满员立即返回；
/// - `Some(0)` = `queue:0`：与 reject 同样不等，但错误面是 `queue_timeout`；
/// - `Some(ms)` = `queue:<ms>`：最多等 `ms`，超时返回 `QueueTimeout`。
///
/// 返回的 permit 由调用方持有到本轮 HTTP 响应结束；`acquire` 被 timeout
/// 丢弃时 Tokio 会从公平等待队列摘除，不会在后台继续占位。
async fn acquire_turn_slot(
    gate: &Arc<tokio::sync::Semaphore>,
    admission_wait: Option<usize>,
) -> std::result::Result<tokio::sync::SemaphorePermit<'_>, GateReject> {
    use tokio::sync::TryAcquireError;
    let try_once = |wait_code: GateReject| {
        gate.try_acquire().map_err(|e| match e {
            TryAcquireError::NoPermits => wait_code,
            TryAcquireError::Closed => GateReject::Closed,
        })
    };
    match admission_wait {
        None => try_once(GateReject::NoSlot),
        Some(0) => try_once(GateReject::QueueTimeout { waited_ms: 0 }),
        Some(ms) => {
            match tokio::time::timeout(std::time::Duration::from_millis(ms as u64), gate.acquire())
                .await
            {
                Ok(Ok(permit)) => Ok(permit),
                Ok(Err(_closed)) => Err(GateReject::Closed),
                Err(_elapsed) => Err(GateReject::QueueTimeout {
                    waited_ms: ms as u64,
                }),
            }
        }
    }
}

/// **服务面准入 429**（提交前，SSE 头尚未发送 —— 一律 JSON 错误体）。
async fn respond_gate_reject(
    w: &mut tokio::net::TcpStream,
    reject: GateReject,
    admission_wait: Option<usize>,
) -> std::io::Result<()> {
    let (code, msg) = match reject {
        GateReject::NoSlot => (
            "no_slot",
            "服务端并发位已满 —— 在跑请求优先；请按 Retry-After 退避重试".to_string(),
        ),
        GateReject::QueueTimeout { waited_ms } => (
            "queue_timeout",
            format!("并发位排队 {waited_ms}ms 仍满 —— 请按 Retry-After 退避重试"),
        ),
        GateReject::Closed => ("no_slot", "服务端正在收摊，暂不接收新请求".to_string()),
    };
    // 没有引擎 EWMA 可借：按本档的等待预算给退避（至少 1s，最多 30s）。
    let retry_ms = admission_wait.unwrap_or(1000).max(1000) as u64;
    let reject = owl_engine::turn::AdmissionReject::new(code, Some(retry_ms), msg.clone());
    let retry = retry_after_secs(&reject).to_string();
    http::respond_json_hdr(
        w,
        429,
        &error_json_rate_limit(code, &msg),
        &[("Retry-After", retry.as_str())],
    )
    .await
}

// 结构性豁免(2026-11-02 clippy 清理):派发/契约 ABI:参数表就是调用面,拆结构体会把每个调用点变成二次装箱
#[allow(clippy::too_many_arguments)]
/// **`w` 是具体 `TcpStream` 而不是泛型 `AsyncWrite`**(2026-11-03):流式循环要多
/// 一路事件源 —— **读半 FIN**(`peek`,非消费)。只有 `TcpStream` 能 `peek`;调用点
/// 只有 `main::handle` 一处 ⇒ 具体化零代价。
pub(crate) async fn chat(
    w: &mut tokio::net::TcpStream,
    body: &[u8],
    tx: EngineClient,
    model_name: &str,
    tpl: &Arc<ChatTpl>,
    agent: &AgentCfg,
    // `/debug/agent` 诊断环(G5②):每轮必落一条(`TurnLedger` 的 Drop 是兜底网)
    trace: &Arc<AgentTrace>,
    // **并发 permit**：在会话解析之后取（同会话的排队交给引擎，不再占位）
    gate: &Arc<tokio::sync::Semaphore>,
    // 原始请求 JSON 落盘目录（None = 关）
    request_dump_dir: Option<&std::path::Path>,
    // 视觉塔是否已装载（false = 纯文本档；带图请求在渲染/预处理前早拒）
    vision_enabled: bool,
    // 单图像素上限（视觉预处理封顶；0 = 内置 4096² = 不缩）
    vision_max_pixels: usize,
    // 图像前缀无感删除档位：未显式 owl_evict 的图默认进入可删候选
    vision_image_evict: bool,
) -> std::io::Result<()> {
    let t_handler = std::time::Instant::now();
    if let Some(dir) = request_dump_dir {
        dump_request(dir, body);
    }
    let t_parse = std::time::Instant::now();
    let mut req: ChatRequest = match serde_json::from_slice::<ChatRequest>(body) {
        Ok(r) => r,
        Err(e) => return http::respond_json(w, 400, &error_json(format!("请求体非法: {e}"))).await,
    };
    if let Err(e) = req
        .validate()
        .and_then(|_| req.stop_strings().map(|_| ()))
        .and_then(|_| req.normalize_tool_calls())
    {
        return http::respond_json(w, 400, &error_json(e)).await;
    }
    let d_parse = t_parse.elapsed();
    // 切断 preserve_thinking 自污染：历史 assistant thinking 里若残留半截
    // 工具标记（旧版流式泄漏 / 客户端历史），渲染前直接清掉该 reasoning。
    let poisoned = req.strip_poisoned_reasoning();
    if poisoned > 0 {
        owl_shared::log_warn!(
            "chat",
            "历史消息中有 {poisoned} 条 assistant reasoning 含残缺工具标记 ⇒ 已在渲染前清理"
        );
    }
    // **纯文本档早拒图**(2026-12-02):不要先做 base64 解码/模板 expand,
    // 更不能让引擎在 submit 才报“无视觉塔”。带图 = 请求能力声明与档位
    // 不匹配,属于 400,且错误要在服务面就可读。
    if !vision_enabled && (req.has_images() || req.has_videos()) {
        return http::respond_json(
            w,
            400,
            &error_json(
                "本档 [vision] enabled=false：模型没有装载视觉塔，不能接收图片。\
                 请移除 messages[].content 里的 image/image_url 块，或切换到视觉档。"
                    .to_string(),
            ),
        )
        .await;
    }
    // 图片删除的文本尾部空白归一(渲染前;模板 |trim 与有图/无图形态统一)。
    let _ = req.normalize_multipart_text();
    for wmsg in req.warnings() {
        // 未知字段是客户端兼容提示，不是每轮都值得 WARN；默认档位下不刷屏。
        owl_shared::log_debug!("chat", "收下但暂未生效(AGT-06 后仅余未知字段):{wmsg}");
    }
    let stop = match req.stop_strings() {
        Ok(s) => s,
        Err(e) => return http::respond_json(w, 400, &error_json(e)).await,
    };
    let mode = if req.stream {
        ReplyMode::Stream
    } else {
        ReplyMode::Aggregate
    };
    let model_name = req.model.as_deref().unwrap_or(model_name);
    let (max_new, clamped) = req.max_new(agent);
    if clamped {
        owl_shared::log_warn!(
            "chat",
            "max_tokens={:?} 超出本档上限 {},已夹紧(改 [runtime] max_generation_length 随池定档放开)",
            req.max_tokens,
            agent.max_generation_length
        );
    }
    // 思考档位(AGT-07):OpenAI `reasoning_effort` **直通模板变量**
    // (模板自持值域: none|low|medium|high|xhigh|…)。请求 > 配置缺省
    let kw = req.effective_template_kwargs(&agent.vars);
    let kw_ref = if kw.is_empty() { None } else { Some(&kw) };
    // 模板变量 + 请求 kwargs 合并后的思考态（splitter / 日志 / 诊断同一份）
    let thinking = req.enable_thinking(
        &agent.vars,
        req.tools.as_ref().is_some_and(|t| !t.is_empty()),
    );
    // ── 会话身份 ──
    //
    // OpenAI Chat Completions 是无状态协议：不要求客户端传 session/branch。
    // 引擎按 prompt 内容自己做前缀匹配与 GDN 边界召回；服务面只保留引擎
    // 返回的内部 session 用于断流取消（见 Accepted 帧）。
    // 显式会话键（`"session"` / `"user"` 字段）；缺省 = None ⇒ 引擎按内容身份
    // 猜会话（引擎侧有"历史必须是真前缀"的严格守卫，见 `admission.rs`）。
    let mut session: Option<u64> = req.session_key();
    // **并发位（N7）**：在渲染/图像预处理**之前**取。`reject` 档满员 = 立即 429，
    // 不白做 100k prompt 渲染/视觉预处理；`queue:<ms>` 档最多等预算再 429。
    let _permit = match acquire_turn_slot(gate, agent.queue_wait_ms).await {
        Ok(permit) => permit,
        Err(GateReject::Closed) => {
            return http::respond_json(w, 503, &error_json("引擎退役")).await
        }
        Err(reject) => return respond_gate_reject(w, reject, agent.queue_wait_ms).await,
    };
    // 渲染:唯一权威 = 快照模板(§4.3 R2);模板拒(如 system 含图像)= 400
    let t_render = std::time::Instant::now();
    let mut prompt = match tpl.render(RenderArgs {
        messages: &req.messages,
        tools: req.tools.as_deref(),
        add_generation_prompt: true,
        template_kwargs: kw_ref,
    }) {
        Ok(p) => p,
        Err(e) => return http::respond_json(w, 400, &error_json(e.to_string())).await,
    };
    let d_render = t_render.elapsed();
    // 图像:预处理(与模板顺序一致)+ **占位 token 展开**:
    // 模板对每张图只发一个 `<|image_pad|>`;视觉塔要求 `grid_h*grid_w/4` 个。
    let t_images = std::time::Instant::now();
    let images = match req.images(vision_max_pixels, vision_image_evict) {
        Ok(v) => v,
        Err(e) => return http::respond_json(w, 400, &error_json(e)).await,
    };
    let d_image_pre = t_images.elapsed();
    let t_expand = std::time::Instant::now();
    if !images.is_empty() {
        prompt = match expand_image_pads(&prompt, &images) {
            Ok(p) => p,
            Err(e) => return http::respond_json(w, 400, &error_json(e)).await,
        };
    }
    let d_expand = t_expand.elapsed();
    let d_images = t_images.elapsed();
    // **视频**（2026-12-15）：抽帧 + 像素预处理（ffprobe/ffmpeg，阻塞面）+
    // `<|video_pad|>` 展开成 `grid_t*(h/2)*(w/2)` 个。
    let t_videos = std::time::Instant::now();
    let videos = match req.videos(&crate::domain::vision::VideoArgs {
        max_pixels: vision_max_pixels,
    }) {
        Ok(v) => v,
        Err(e) => return http::respond_json(w, 400, &error_json(e)).await,
    };
    if !videos.is_empty() {
        prompt = match expand_video_pads(&prompt, &videos) {
            Ok(p) => p,
            Err(e) => return http::respond_json(w, 400, &error_json(e)).await,
        };
    }
    let _d_videos = t_videos.elapsed();
    let video_count = videos.len();
    let video_tokens = videos
        .iter()
        .map(|v| {
            let (gt, gh, gw) = v.video.grid;
            gt * (gh / 2) * (gw / 2)
        })
        .sum::<usize>();
    let video_frames = videos.iter().map(|v| v.video.frames).sum::<usize>();
    let (sink_tx, mut sink_rx) = mpsc::channel::<StreamEvent>(SINK_CAPACITY);
    // 请求级图像事实（日志/诊断；图像 token = 视觉占位展开量的真源）。
    let image_count = images.len();
    let image_tokens = images
        .iter()
        .map(|i| (i.image.grid.1 * i.image.grid.2) / 4)
        .sum::<usize>();
    let evict_images = images.iter().filter(|i| i.evict).count();
    // G5②:诊断环开账(此后的每一条返回路径都可见 —— 显式 fail 或 Drop 兜底)
    let mut led = TurnLedger::new(trace);
    // **跳轮重复探测**(2026-10-31;只可见):模型反复发同一个 tool_call 时
    // 上下文尾部同形 ⇒ 输出逐字复现的固定点(生产实录 17 轮)。这里只记账 +
    // WARN,不改生成 —— 升级成提示注入/截断是另一道裁决。
    let mut repeat = crate::repeat_guard::scan(&req.messages);
    if let Some(f) = repeat.as_ref() {
        if f.triggered()
            && (f.trailing_same == crate::repeat_guard::REPEAT_MIN
                || f.trailing_same.is_multiple_of(8))
        {
            // 同一 streak 只在触发点和 8 的倍数处留痕；否则每个 turn 一行会埋掉真信号。
            owl_shared::log_warn!(
                "chat",
                "跳轮重复(可见态):{} —— 客户端连续重发同一调用;本轮未做干预",
                f.summary()
            );
        }
    }
    led.set_req(ReqFacts {
        model: model_name.to_string(),
        stream: mode == ReplyMode::Stream,
        messages: req.messages.len(),
        roles: req
            .messages
            .iter()
            .filter_map(|m| m.get("role").and_then(|r| r.as_str()))
            .collect::<Vec<_>>()
            .join(","),
        tools: req.tools.as_ref().map(|t| t.len()).unwrap_or(0),
        images: image_count,
        image_tokens,
        evict_images,
        thinking,
        reasoning_effort: req.reasoning_effort.clone(),
        session,
        max_new,
        ignore_eos: req.ignore_eos,
        stop: stop.len(),
        repeat: repeat.take(),
    });
    led.set_prompt(&prompt);
    let chat_opts = TurnOpts {
        ignore_eos: req.ignore_eos,
        sampler: req.sampler_override_for(thinking, agent.sampling_instruct.as_ref()),
        stop,
        seed: req.seed.map(|s| s as u64),
        // 直接显存地板(**per-turn**,设计卷 §2.4/§23.5):OpenAI 面暂无
        // 扩展字段 —— 走引擎 `knobs.dense_floor`(缺省 `Strict`)。
        // 将来加请求字段时在这里映射;非 `Strict` 由引擎**响亮拒**
        // (选择层 B 轴未落地,地板语义无从兼现)。
        dense_floor: None,
        images,
        videos,
    };
    let t_submit = std::time::Instant::now();
    // 自动重试（见下）：原 prompt / opts 留一份，仅在「空思考自停 / 畸形工具块」
    // 这种零正文零工具结果的失败轮重用；正常路径只多一次 clone。
    let retry_prompt = prompt.clone();
    let retry_opts = chat_opts.clone();
    if tx
        .chat(session, prompt, max_new, chat_opts, sink_tx)
        .await
        .is_err()
    {
        return http::respond_json(w, 503, &error_json("引擎退役")).await;
    }
    let d_submit = t_submit.elapsed();

    // 首笔:受理确认 / 提交拒绝(预算越界等,submit 边界落地)
    let mut usage = Usage::default();
    // 预算被夹紧 ⇒ 响应头如实带出（`X-Owl-Max-New`；非私有 body 字段）
    let mut clamped_max_new: Option<usize> = None;
    let mut turn = match sink_rx.recv().await {
        Some(StreamEvent::Accepted {
            session: accepted_session,
            turn,
            prompt_tokens,
            cached_tokens,
            max_new,
        }) => {
            session = Some(accepted_session);
            usage.prompt = prompt_tokens;
            usage.cached = cached_tokens;
            // 预算被准入夹紧 ⇒ 如实留痕（客户端会看到 finish_reason=length）
            if max_new < req.max_new(agent).0 {
                clamped_max_new = Some(max_new);
                owl_shared::log_warn!(
                    "chat",
                    "生成预算被夹紧:请求 {} → 实际 {max_new}(session {accepted_session:#x} turn {turn})",
                    req.max_new(agent).0
                );
            }
            owl_shared::log_info!(
                "chat",
                "受理 session {accepted_session:#x} turn {turn}(stream={};tools={};images={image_count}/tokens={image_tokens}/evict={evict_images};videos={video_count}/frames={video_frames}/tokens={video_tokens};think={};prompt={prompt_tokens};cached={cached_tokens};max_new={max_new};handler={}ms; parse={:?} render={:?} images={:?}(pre={:?} expand={:?}) submit={:?})",
                mode == ReplyMode::Stream,
                req.tools.as_ref().map(|t| t.len()).unwrap_or(0),
                thinking,
                t_handler.elapsed().as_millis(),
                d_parse,
                d_render,
                d_images,
                d_image_pre,
                d_expand,
                d_submit,
            );
            Some((accepted_session, turn))
        }
        Some(StreamEvent::Rejected { err }) => {
            led.fail(format!("提交被拒:{err}"));
            // **容量拒绝**（引擎 submit 边界的结构化 `AdmissionReject`）⇒ 429；
            // 其余（预算越界）仍走 pi 能认的 400 context-overflow 报文。
            if let Some(reject) = err.reject() {
                let retry = retry_after_secs(reject).to_string();
                return http::respond_json_hdr(
                    w,
                    429,
                    &error_json_rate_limit(
                        reject.code(),
                        "服务端容量不足（排队已满）—— 请按 Retry-After 退避重试",
                    ),
                    &[("Retry-After", retry.as_str())],
                )
                .await;
            }
            return http::respond_json(w, 400, &error_json_for_reject(err.message().to_string()))
                .await;
        }
        // 契约:首笔必为 Accepted/Rejected(executor 在 pump 前投递)⇒ 不会走到
        // 这里(真走到 = 协议序错乱,不静默吞)
        Some(StreamEvent::CachedTokens { .. }) => {
            return http::respond_json(w, 503, &error_json("协议序错乱:缓存校正帧先于受理确认"))
                .await
        }
        _ => return http::respond_json(w, 503, &error_json("引擎退役")).await,
    };

    let id = completion_id();
    let schemas = ToolSchemas::from_tools(req.tools.as_deref().unwrap_or(&[]));
    let mut splitter: Box<dyn ChannelParser> = agent.tool_parser.build(thinking, schemas);
    owl_shared::log_debug!(
        "chat",
        "三通道解析器:{} (thinking={thinking})",
        splitter.name()
    );
    let mut acc = Agg {
        seed: unix().as_nanos() as u64,
        ..Default::default()
    };
    // role 首帧延到首个内容帧(2026-10-02:提前发会让测速端把 HTTP 往返
    // 当 TTFT,长 prompt 的 prefill 全被藏进首帧延迟)
    let mut role_sent = false;
    // 工具协议错误(畸形/缺 required/未知工具):一旦置位,后续通道全部静音,
    // 终态按错误收口 —— 绝不再把半截工具块或空 stop 当正常结果返回。
    let mut protocol_error: Option<&'static str> = None;
    // 写失败 ⇒ 显式弃置引擎 turn(AGT-10):executor 侧虽会在下次投递失败时
    // 发现,但显式 abort 立刻停(长思考/长输出下差几十秒 GPU)。
    // 注:宏必须在 `acc`/`role_sent` 作用域内定义 —— macro_rules 卫生:
    // 宏体内标识符按**定义点**解析,定义在前就看不到(实测踩过)
    macro_rules! emit {
        ($items:expr) => {
            if let Err(e) = emit_items(
                w,
                mode,
                &id,
                model_name,
                &mut acc,
                &mut role_sent,
                &mut protocol_error,
                $items,
            )
            .await
            {
                // **先关 sink 再等回执**(2026-10-20 真机定谳):本任务若还持有
                // `sink_rx` 等 abort 回执,executor 的投递就一直成功 ⇒ 它**察觉不到**
                // 断流,会把整个 turn 跑完(实测:256 tok 的流断掉后仍烧满 5s+,
                // 回执超时、队列位也被拖住)。`close()` 让 executor 下一笔投递失败
                // ⇒ 走既有 "断流 ⇒ 弃置"(≤1 采样步)。
                sink_rx.close();
                abort_turn(&tx, session, turn.map(|(_, t)| t)).await;
                return Err(e);
            }
        };
    }
    // **断流收尾单一路径**:日志 → 关 sink → 指名取消 → 等回执 → 返回。
    // 三处断流源(保活写失败 / 对端 FIN / select 里的保活到点)共用它 ——
    // 旧版三份手写序列,改一处漏两处。
    macro_rules! drop_turn {
        ($fmt:literal $(, $arg:expr)*) => {{
            owl_shared::log_info!("chat", $fmt, $($arg),*);
            close_and_abort(&mut sink_rx, &tx, session, turn).await;
            return Ok(());
        }};
    }
    if mode == ReplyMode::Stream {
        match clamped_max_new {
            Some(m) => {
                let v = m.to_string();
                http::respond_sse_head_hdr(w, &[("X-Owl-Max-New", v.as_str())]).await?
            }
            None => http::respond_sse_head(w).await?,
        }
    }
    // **N7 定谳：服务面只在提交前守 `max_wait`**（见 `acquire_turn_slot`）。
    // 提交后的池准入排队由引擎 `admission_gate` 自己的预算收口；服务面不再
    // 用“尚未见到 Prefill”猜“还在排队”—— 长 prompt 的首个 chunk 本身就可能
    // 超过 `max_wait`（实测 1200 tok / 500ms 档被误杀）。
    //
    // **静默保活**(传输层定值,见 `SSE_KEEPALIVE_MS`;2026-11-03):长 prefill 期间流上
    // 一个字节都不写 ⇒ chunked 写永远不会失败 ⇒ 对端 FIN 无人察觉 ⇒ **引擎把
    // 整段 prefill 白跑完**(真机:前端在 100k prompt 的 prefill 中断开,引擎仍
    // 跑满 50s)。这里按周期写一帧 SSE **注释**(`: keepalive`;解析器按规范忽略),
    // 写失败 = 连接已死 ⇒ 立刻弃流 + 弃置 turn。
    let mut attempts_left: usize = 2;
    let mut retry_count: usize = 0;
    let ka_wait = std::time::Duration::from_millis(SSE_KEEPALIVE_MS);
    let mut ka_at = if mode == ReplyMode::Stream {
        Some(tokio::time::Instant::now() + ka_wait)
    } else {
        None
    };
    loop {
        // **保活到点即发**(必须在等事件之前判):`Prefill` 事件本身**不写字节**,
        // 而它每 chunk 就来一笔(0.7~1.2s);若把保活判断放在 select 分支里,
        // 密集事件会把它永久饿死(实测:28k prompt 的 prefill 期间一个保活帧都没发,
        // 断流照样白跑到尾)。
        if ka_at.is_some_and(|t| tokio::time::Instant::now() >= t) {
            if let Err(e) = http::sse_comment(w, "keepalive").await {
                drop_turn!(
                    "保活帧写失败({e}) ⇒ 客户端已断流,弃置 turn {:?}(prefill 阶段也可停)",
                    turn.map(|(_, t)| t)
                );
            }
            ka_at = Some(tokio::time::Instant::now() + ka_wait);
            continue;
        }
        let next = tokio::select! {
            biased;
            // ① 引擎事件优先
            v = sink_rx.recv() => v,
            // ①' **对端 FIN(读半 EOF)—— 真正的断流事件源**
            //
            // 为什么要这一路:`peek` 非消费、**不需要先写**。客户端正常关闭
            // (浏览器/前端 abort/SDK close)会送 FIN ⇒ 这里**立刻**醒,不必等
            // 保活帧到点(那一档是给"没有 FIN 的掉线"兜底的)。
            // 有数据(HTTP 管线化)= 无法区分后续 EOF ⇒ 本请求内不再盯(还在
            // `peer_fin` 里永久挂起),由保活帧兜底。
            _ = peer_fin(w) => {
                drop_turn!(
                    "读半就绪=对端已关(FIN 或 RST)⇒ 客户端已断流,弃置 turn {:?}(prefill 阶段也可停)",
                    turn.map(|(_, t)| t)
                );
            }
            // ② 静默到点 ⇒ 写一帧注释(失败 = 断流)
            _ = sleep_until_opt(ka_at) => {
                match http::sse_comment(w, "keepalive").await {
                    Ok(()) => {
                        ka_at = Some(tokio::time::Instant::now() + ka_wait);
                        continue;
                    }
                    Err(e) => {
                        // 与 `emit!` 同一处置:先关 sink(executor 下一笔投递失败 ⇒
                        // 走"断流 ⇒ 弃置"),再指名取消 + 等回执
                        drop_turn!(
                            "保活帧写失败({e}) ⇒ 客户端已断流,弃置 turn {:?}(prefill 阶段也可停)",
                            turn.map(|(_, t)| t)
                        );
                    }
                }
            }
        };
        // 只有**真的写了字节**的事件才重置保活计时:`Token` 的处理会写 SSE 帧
        // 与 flush;`Prefill`/`Session` 只改账本、一字节不写 ⇒ 不能重置(否则
        // 每 chunk 一笔 Prefill 就把保活推到 1s 之外,断流永远探不到)。
        if ka_at.is_some()
            && matches!(
                next,
                Some(StreamEvent::Turn(
                    TurnEvent::Token { .. }
                        | TurnEvent::Completed { .. }
                        | TurnEvent::Failed { .. }
                ))
            )
        {
            ka_at = Some(tokio::time::Instant::now() + ka_wait);
        }
        match next {
            Some(StreamEvent::Turn(TurnEvent::Token { delta, control, .. })) => {
                usage.completion += 1;
                led.first_token(); // TTFT(幂等)
                let items = if control {
                    splitter.push_control(&delta)
                } else {
                    splitter.push(&delta)
                };
                emit!(items);
            }
            // Prefill 进度帧(末笔 total = prompt token 数,入 usage)
            Some(StreamEvent::Turn(TurnEvent::Prefill { total, .. })) => {
                usage.prompt = total;
            }
            // 缓存校正帧(AGT-12):块级前缀缓存命中的真值(覆盖 submit 时估值)
            Some(StreamEvent::CachedTokens {
                turn: t,
                cached_tokens,
            }) => {
                if turn.map(|(_, x)| x) == Some(t) && cached_tokens != usage.cached {
                    owl_shared::log_info!(
                        "chat",
                        "turn {t} 前缀命中校正 {}(submit 时估值 {})",
                        cached_tokens,
                        usage.cached
                    );
                    usage.cached = cached_tokens;
                }
            }
            Some(StreamEvent::Turn(TurnEvent::Completed {
                text,
                finish,
                stats,
                ..
            })) => {
                let items = splitter.finish();
                emit!(items);
                // **空思考自停 / 畸形工具块自动重试**：模型偶尔在 `` 之前
                // 吐出半截工具标记后直接 EOS（流式上只看到 reasoning_content，
                // 正文/工具全空，客户端于是终止）。随机采样重试同一请求通常
                // 即可恢复；只在「零正文 + 零工具 + 未闭合思考或工具协议错」
                // 时重试，最多 2 次，且不向客户端发 stop（保留同一 SSE 轮）。
                let bad_finish = matches!(finish, owl_engine::turn::FinishReason::Stop)
                    && splitter.tool_calls() == 0
                    && !acc.saw_text
                    && (splitter.unclosed_think()
                        || protocol_error.is_some()
                        || splitter.reasoning_steps() > 0);
                if bad_finish && attempts_left > 0 {
                    attempts_left -= 1;
                    retry_count += 1;
                    owl_shared::log_warn!(
                        "chat",
                        "turn {:?} 异常空轮(finish=stop;tools=0;content=0;think_unclosed={};malformed={}) ⇒ 自动重试 {}/{}（丢弃本轮 reasoning={}tokens）",
                        turn.map(|(_, t)| t),
                        splitter.unclosed_think(),
                        splitter.malformed(),
                        retry_count,
                        retry_count + attempts_left,
                        splitter.reasoning_steps(),
                    );
                    splitter = agent.tool_parser.build(
                        thinking,
                        ToolSchemas::from_tools(req.tools.as_deref().unwrap_or(&[])),
                    );
                    protocol_error = None;
                    acc.saw_text = false;
                    acc.reason.clear();
                    let (new_tx, mut new_rx) = mpsc::channel::<StreamEvent>(SINK_CAPACITY);
                    if tx
                        .chat(session, retry_prompt.clone(), max_new, retry_opts.clone(), new_tx)
                        .await
                        .is_err()
                    {
                        let msg = "引擎退役(自动重试提交失败)";
                        return match mode {
                            ReplyMode::Stream => {
                                let _ = http::sse_data(w, &error_json(msg).to_string()).await;
                                let _ = http::sse_data(w, "[DONE]").await;
                                let _ = http::sse_end(w).await;
                                Ok(())
                            }
                            ReplyMode::Aggregate => {
                                http::respond_json(w, 503, &error_json(msg)).await
                            }
                        };
                    }
                    let first = new_rx.recv().await;
                    match first {
                        Some(StreamEvent::Accepted {
                            session: s2,
                            turn: t2,
                            prompt_tokens,
                            cached_tokens,
                            max_new: m2,
                        }) => {
                            session = Some(s2);
                            usage.prompt = prompt_tokens;
                            usage.cached = cached_tokens;
                            if m2 < req.max_new(agent).0 {
                                clamped_max_new = Some(m2);
                            }
                            turn = Some((s2, t2));
                            sink_rx = new_rx;
                            owl_shared::log_info!(
                                "chat",
                                "自动重试受理 session {s2:#x} turn {t2}(prompt={prompt_tokens};cached={cached_tokens})"
                            );
                            ka_at = if mode == ReplyMode::Stream {
                                Some(tokio::time::Instant::now() + ka_wait)
                            } else {
                                None
                            };
                            continue;
                        }
                        Some(StreamEvent::Rejected { err }) => {
                            let msg = format!("自动重试被拒:{}", err.message());
                            return match mode {
                                ReplyMode::Stream => {
                                    let _ = http::sse_data(w, &error_json(&msg).to_string()).await;
                                    let _ = http::sse_data(w, "[DONE]").await;
                                    let _ = http::sse_end(w).await;
                                    Ok(())
                                }
                                ReplyMode::Aggregate => {
                                    http::respond_json(w, 400, &error_json(&msg)).await
                                }
                            };
                        }
                        _ => {
                            let msg = "引擎退役(自动重试未受理)";
                            return match mode {
                                ReplyMode::Stream => {
                                    let _ = http::sse_data(w, &error_json(msg).to_string()).await;
                                    let _ = http::sse_data(w, "[DONE]").await;
                                    let _ = http::sse_end(w).await;
                                    Ok(())
                                }
                                ReplyMode::Aggregate => {
                                    http::respond_json(w, 503, &error_json(msg)).await
                                }
                            };
                        }
                    }
                }
                // **部分可救**(2026-10-31):协议错误只在"一个调用都没拿到"时才
                // 让整轮失败。已有合法调用 ⇒ 照常返回,畸形块只留 WARN ——
                // 把整轮换成错误会让客户端拿同一上下文重放(模型原地复读)。
                if let Some(kind) = protocol_error {
                    if !acc.tools.is_empty() {
                        owl_shared::log_warn!(
                            "chat",
                            "turn {:?} 含畸形工具块({kind}),但已取得 {} 个合法调用 ⇒ 照常返回",
                            turn.map(|(_, t)| t),
                            acc.tools.len()
                        );
                    }
                }
                // **长度截断 ≠ 协议错误**(2026-10-31 实测):`max_tokens` 用完导致
                // 工具块半截(`<function=bash><parameter=command>curl -s "http://`)
                // 时,旧行为 = 502 ⇒ 客户端拿同一请求重放 ⇒ 同样截断 ⇒ 复读。
                // 长度截断是**客户端的预算问题**,如实回 `finish_reason="length"`
                // (上层雷同 OpenAI/vLLM),由客户端决定加预算或换姿势。
                let len_cut = matches!(finish, owl_engine::turn::FinishReason::Length);
                if protocol_error.is_some() && len_cut {
                    owl_shared::log_warn!(
                        "chat",
                        "turn {:?} 因 **length 截断**导致工具块不完整 ⇒ 按 length 返回(不判协议错误)",
                        turn.map(|(_, t)| t)
                    );
                }
                if let Some(kind) = protocol_error.filter(|_| acc.tools.is_empty() && !len_cut) {
                    let msg =
                        format!("模型工具调用不符合 OpenAI 协议({kind});服务端已拒绝返回无效结果");
                    led.fail(msg.clone());
                    owl_shared::log_warn!(
                        "chat",
                        "turn {:?} 工具协议错误({kind}) ⇒ 拒绝正常完成",
                        turn.map(|(_, t)| t)
                    );
                    return match mode {
                        ReplyMode::Stream => {
                            let mut chunk = chunk_json(&id, model_name, json!({}), Some("error"));
                            chunk["error"] = json!({
                                "message": msg,
                                "type": "tool_call_error",
                                "code": kind,
                            });
                            http::sse_data(w, &chunk.to_string()).await?;
                            http::sse_data(w, "[DONE]").await?;
                            http::sse_end(w).await?;
                            Ok(())
                        }
                        ReplyMode::Aggregate => {
                            http::respond_json(
                                w,
                                502,
                                &json!({"error": {
                                    "message": msg,
                                    "type": "tool_call_error",
                                    "code": kind,
                                }}),
                            )
                            .await
                        }
                    };
                }
                // 思考相位真账(在 finish 之后取:本 turn 再无 push)
                usage.reasoning = splitter.reasoning_steps();
                // 有工具调用 ⇒ finish_reason = tool_calls(pi 的 mapStopReason 只认
                // stop/length/tool_calls 三者);strays 非零 = 值得一条日志
                if splitter.strays() > 0 {
                    owl_shared::log_warn!(
                        "chat",
                        "turn {:?} 出现 {} 个游标标记(已吞掉不泄漏)",
                        turn.map(|(_, t)| t),
                        splitter.strays()
                    );
                }
                let reason = if splitter.tool_calls() > 0 {
                    "tool_calls"
                } else {
                    match finish {
                        owl_engine::turn::FinishReason::Stop => "stop",
                        owl_engine::turn::FinishReason::Length => "length",
                    }
                };
                // **用引擎终态真值覆盖 usage**（2026-11-28）：`Accepted` 的
                // `cached_tokens` 是 submit 时估值（gapped/leave-gap 轮常为 0），
                // 真值在 `TurnStats.cached_tokens`（起跑时 `cached_start`）。
                // CachedTokens 校正帧可能因首事件次序漏发；终态必须精确覆盖，
                // 不能只取 max —— 估值高于真值时同样会把命中率报大。
                apply_completed_usage(&mut usage, stats.prompt_tokens, stats.cached_tokens);
                // **单轮诊断主日志**(2026-10-25):TTFT / prefill / decode /
                // cache / spec AL 同一条,服务面日志不再只有"完成"。
                // TTFT 含排队与 HTTP;prefill/decode 来自引擎侧 TurnStats
                // (起跑→首 token / 首 token→终态),两者口径分开。
                let ttft_ms = led.ttft_ms().unwrap_or(0);
                let cache_pct = if usage.prompt > 0 {
                    usage.cached as f64 * 100.0 / usage.prompt as f64
                } else {
                    0.0
                };
                owl_shared::log_info!(
                    "chat",
                    "turn {:?} 指标: ttft={}ms; prefill={}ms/{}tok={:.1}t/s; decode={}ms/{}tok={:.1}t/s; cache={}/{} ({:.1}%); spec rounds={} accepted={} al={:.2}",
                    turn.map(|(_, t)| t),
                    ttft_ms,
                    stats.prefill_ms,
                    stats.prefill_tokens,
                    stats.prefill_tps(),
                    stats.decode_ms,
                    stats.decode_tokens,
                    stats.decode_tps(),
                    usage.cached,
                    usage.prompt,
                    cache_pct,
                    stats.spec_rounds,
                    stats.spec_accepted,
                    stats.spec_al(),
                );
                // G5②:结算诊断环(结构轨迹 + usage + 结局;与 wire 同一份账)
                led.set_events(splitter.structural_trace());
                led.commit(
                    UsageFacts {
                        prompt: usage.prompt,
                        completion: usage.completion,
                        cached: usage.cached,
                        reasoning: usage.reasoning,
                    },
                    OutcomeFacts {
                        finish: Some(reason),
                        tools_called: splitter.tool_calls(),
                        strays: splitter.strays(),
                        malformed: splitter.malformed(),
                        prefill_ms: stats.prefill_ms,
                        decode_ms: stats.decode_ms,
                        prefill_tps: stats.prefill_tps(),
                        decode_tps: stats.decode_tps(),
                        spec_rounds: stats.spec_rounds,
                        spec_accepted: stats.spec_accepted,
                        spec_al: stats.spec_al(),
                        ..Default::default()
                    },
                );
                return match mode {
                    ReplyMode::Stream => {
                        let chunk = chunk_json(&id, model_name, json!({}), Some(reason));
                        http::sse_data(w, &chunk.to_string()).await?;
                        // OpenAI 约定:请求 include_usage 时,末帧(DONE 之前)
                        // 发 choices=[] + usage 真账
                        if req.stream_options.as_ref().is_some_and(|o| o.include_usage) {
                            let mut u = chunk_json(&id, model_name, json!({}), None);
                            u["choices"] = json!([]);
                            u["usage"] = json!({
                                "prompt_tokens": usage.prompt,
                                "completion_tokens": usage.completion,
                                "total_tokens": usage.prompt + usage.completion,
                                "prompt_tokens_details": {"cached_tokens": usage.cached},
                                "completion_tokens_details": {"reasoning_tokens": usage.reasoning},
                            });
                            http::sse_data(w, &u.to_string()).await?;
                        }
                        http::sse_data(w, "[DONE]").await?;
                        // chunked 终止块(不调 = 复用连接上的客户端永远等下一 chunk)
                        http::sse_end(w).await?;
                        owl_shared::log_info!(
                            "chat",
                            "turn {:?} 完成({reason};prompt={};cached={};completion={};tools={};think={}B/text={}B):{}",
                            turn.map(|(_, t)| t),
                            usage.prompt,
                            usage.cached,
                            usage.completion,
                            splitter.tool_calls(),
                            acc.reason.len(),
                            acc.text.len(),
                            preview(&text)
                        );
                        Ok(())
                    }
                    ReplyMode::Aggregate => {
                        let msg = agg_message(&acc, splitter.tool_calls());
                        owl_shared::log_info!(
                            "chat",
                            "turn {:?} 完成({reason};prompt={};cached={};completion={};tools={};think={}B/text={}B)",
                            turn.map(|(_, t)| t),
                            usage.prompt,
                            usage.cached,
                            usage.completion,
                            splitter.tool_calls(),
                            acc.reason.len(),
                            acc.text.len()
                        );
                        let body = completion_json(
                            &id,
                            model_name,
                            &msg,
                            reason,
                            usage.prompt,
                            usage.completion,
                            usage.cached,
                            usage.reasoning,
                        );
                        match clamped_max_new {
                            Some(m) => {
                                let v = m.to_string();
                                http::respond_json_hdr(
                                    w,
                                    200,
                                    &body,
                                    &[("X-Owl-Max-New", v.as_str())],
                                )
                                .await
                            }
                            None => http::respond_json(w, 200, &body).await,
                        }
                    }
                };
            }
            Some(StreamEvent::Turn(TurnEvent::Failed { err, .. })) => {
                led.fail(format!("turn 失败:{err}"));
                // **准入拒绝**(引擎结构化 `AdmissionReject`)：用 OpenAI 协议内的
                // 标准手段表达 —— 非流式 `429 + Retry-After`;流式头已发,走既有
                // 错误帧收口(不自造 SSE 事件类型)。
                if let Some(reject) = err.reject() {
                    let retry = retry_after_secs(reject).to_string();
                    let code = reject.code();
                    let msg = format!(
                        "服务端容量不足（{code}）—— 在跑请求优先;请按 Retry-After 退避重试"
                    );
                    return match mode {
                        ReplyMode::Aggregate => {
                            http::respond_json_hdr(
                                w,
                                429,
                                &error_json_rate_limit(code, &msg),
                                &[("Retry-After", retry.as_str())],
                            )
                            .await
                        }
                        ReplyMode::Stream => {
                            if let Err(e) = http::sse_data(w, &error_json(msg).to_string()).await {
                                owl_shared::log_info!(
                                    "chat",
                                    "准入错误帧写失败(客户端可能已断开): {e}"
                                );
                            }
                            if let Err(e) = http::sse_data(w, "[DONE]").await {
                                owl_shared::log_info!(
                                    "chat",
                                    "准入收尾帧写失败(客户端可能已断开): {e}"
                                );
                            }
                            if let Err(e) = http::sse_end(w).await {
                                owl_shared::log_info!(
                                    "chat",
                                    "准入终止块写失败(客户端可能已断开): {e}"
                                );
                            }
                            Ok(())
                        }
                    };
                }
                let msg = err.message().to_string();
                return match mode {
                    // SSE 中途错误:协议无标准错误帧,error json + DONE 收口
                    ReplyMode::Stream => {
                        // 客户端可能已断开(写失败属正常),但不许静默(律 #1)
                        if let Err(e) = http::sse_data(w, &error_json(&msg).to_string()).await {
                            owl_shared::log_info!(
                                "chat",
                                "流式错误帧写失败(客户端可能已断开): {e}"
                            );
                        }
                        if let Err(e) = http::sse_data(w, "[DONE]").await {
                            owl_shared::log_info!(
                                "chat",
                                "流式收尾帧写失败(客户端可能已断开): {e}"
                            );
                        }
                        // 错误流也要收口(chunked 终止块;失败 = 客户端已走)
                        if let Err(e) = http::sse_end(w).await {
                            owl_shared::log_info!(
                                "chat",
                                "流式终止块写失败(客户端可能已断开): {e}"
                            );
                        }
                        Ok(())
                    }
                    ReplyMode::Aggregate => http::respond_json(w, 500, &error_json(&msg)).await,
                };
            }
            Some(StreamEvent::Turn(_)) => {}
            // 协议不变式:首笔之后不再有 Accepted/Rejected(与断流同处置)
            Some(StreamEvent::Accepted { .. }) | Some(StreamEvent::Rejected { .. })
                if mode == ReplyMode::Stream =>
            {
                led.fail("协议序错乱:受理帧之后再现受理/拒绝帧");
                break;
            }
            Some(StreamEvent::Accepted { .. }) | Some(StreamEvent::Rejected { .. }) => {
                led.fail("引擎连接中断(受理帧之后)");
                return http::respond_json(w, 503, &error_json("引擎连接中断")).await;
            }
            None if mode == ReplyMode::Stream => {
                led.fail("客户端断开(流式;引擎 turn 由 executor 侧弃置)");
                break;
            }
            None => {
                led.fail("引擎连接中断(通道关闭)");
                return http::respond_json(w, 503, &error_json("引擎连接中断")).await;
            }
        }
    }
    // 环外到达 = 流式被 break(协议序错乱 / 客户端断开):补终止块,让复用连接
    // 上的下一个请求有干净帧界(写失败 = 客户端已走,记一条但不改结局)
    if mode == ReplyMode::Stream {
        if let Err(e) = http::sse_end(w).await {
            owl_shared::log_debug!("chat", "SSE 终止块写失败(客户端可能已断开): {e}");
        }
    }
    Ok(())
}

/// **429 错误体**（OpenAI 错误 schema：`type = rate_limit_error` + 稳定 `code`）。
/// 准入拒绝用它 —— 客户端按 `Retry-After` 退避，不需要任何私有字段。
pub fn error_json_rate_limit(code: &str, msg: &str) -> Value {
    json!({
        "error": {
            "message": msg,
            "type": "rate_limit_error",
            "param": Value::Null,
            "code": code,
        }
    })
}

/// **退避秒数**（引擎结构化拒绝的 `retry_in_ms` → `Retry-After`）。
///
/// 口径与旧版一致：`ceil(ms/1000)` 夹在 1..=30（客户端不该被估成分钟级）；
/// 引擎没给估计 = 5s 保守值。**2026-11-16 P3**：输入从错误串改为结构化字段
/// （`AdmissionReject`），服务面不再解析人读文本。
pub fn retry_after_secs(reject: &owl_engine::turn::AdmissionReject) -> u64 {
    reject
        .retry_in_ms()
        .map(|ms| ms.div_ceil(1000).clamp(1, 30))
        .unwrap_or(5)
}

/// 客户端写失败 ⇒ 请求引擎弃置**该 turn**(AGT-10;B5.1 起必须指名)。
///
/// 语义要点(合批档):
/// - `turn` 已知(Accepted 之后)= 精确取消该 turn —— **不许**走"弃当前执行 turn"
///   (那会杀掉同批别家会话的 turn);
/// - `turn` 未知(断在受理帧之前)= 按会话找（P4 后同会话可能有排队 turn，
///   引擎按会话取消最早的那个）；
/// - **等 executor 回执再返回**:让取消在步边界尽快落地（P4 后不再是闸的正确性
///   依赖）。回执超时只告警(不静默)。
async fn abort_turn(tx: &EngineClient, session: Option<u64>, turn: Option<u64>) {
    // 临时会话(None)= 无键可寻;引擎会在 sink drop 后自弃(executor 下一个投递点)
    let Some(session) = session else { return };
    let cancel = tx.cancel(session, turn);
    match tokio::time::timeout(ABORT_ACK_TIMEOUT, cancel).await {
        Ok(Ok(())) | Ok(Err(_)) => {}
        Err(_) => owl_shared::log_warn!(
            "chat",
            "abort 回执超时({ABORT_ACK_TIMEOUT:?};引擎可能正忙) "
        ),
    }
}

/// 断流/取消收尾的**唯一路径**：关 sink → 指名取消 → 等回执。
///
/// 次序不可互换（2026-10-20 真机定谳）：本任务若还持有 `sink_rx` 等 abort 回执，
/// 引擎的投递就一直成功 ⇒ 它**察觉不到**断流，会把整个 turn 跑完（实测：256 tok
/// 的流断掉后仍烧满 5s+）。`close()` 让引擎下一笔投递失败 ⇒ 走既有「断流 ⇒ 弃置」
/// （≤1 采样步），再叠加一次指名取消。
async fn close_and_abort(
    sink: &mut mpsc::Receiver<StreamEvent>,
    tx: &EngineClient,
    session: Option<u64>,
    turn: Option<(u64, u64)>,
) {
    sink.close();
    abort_turn(tx, session, turn.map(|(_, t)| t)).await;
}

/// 三通道产出 → SSE 帧(流式)或聚合器(非流式);role 首帧在此处懒发
// 结构性豁免(2026-11-02 clippy 清理):派发/契约 ABI:参数表就是调用面,拆结构体会把每个调用点变成二次装箱
#[allow(clippy::too_many_arguments)]
/// **等对端关闭(FIN)**:`peek` 不消费任何字节。
///
/// 判据:
/// - `Ok(0)` ⇒ EOF(对端发了 FIN)⇒ 本 future 返回 ⇒ 断流;
/// - `Ok(n>0)` ⇒ 有数据(HTTP 管线化的下一个请求 / 非法提前写)⇒ **永久挂起**:
///   本请求内不再用这条路探测(数据必须留给下一轮 `read_request` 消费);
/// - `Err(_)` ⇒ 连接已坏 ⇒ 同样算断流。
async fn peer_fin(s: &tokio::net::TcpStream) {
    let mut b = [0u8; 1];
    loop {
        match s.peek(&mut b).await {
            Ok(0) | Err(_) => return,
            Ok(_) => std::future::pending::<()>().await,
        }
    }
}

/// `select!` 分支用的"到点唤醒":`None` ⇒ 永不就绪(`select!` 的分支表达式
/// 即使被 `if` 关掉也会被**构造**,所以不能用 `Option` 直接 await)。
async fn sleep_until_opt(at: Option<tokio::time::Instant>) {
    match at {
        Some(t) => tokio::time::sleep_until(t).await,
        None => std::future::pending().await,
    }
}

// 结构性豁免(2026-11-03 clippy 收口):SSE 帧的**全部**上下文(写口/模式/会话 id/
// 模型名/聚合账/role 首帧位/协议错位/待发项)都是逐帧必需;打包成 struct 只会在
// 调用点重复同一组字段名(宏 `emit!` 的定义点还要再抖一遍)。
#[allow(clippy::too_many_arguments)]
async fn emit_items<W: tokio::io::AsyncWrite + Unpin>(
    w: &mut W,
    mode: ReplyMode,
    id: &str,
    model: &str,
    acc: &mut Agg,
    role_sent: &mut bool,
    protocol_error: &mut Option<&'static str>,
    items: Vec<Item>,
) -> std::io::Result<()> {
    if protocol_error.is_some() {
        return Ok(());
    }
    for it in items {
        if protocol_error.is_some() {
            break;
        }
        match it {
            Item::Delta { chan, text } => {
                if mode == ReplyMode::Stream {
                    if !*role_sent {
                        *role_sent = true;
                        let first = chunk_json(
                            id,
                            model,
                            json!({"role": "assistant", "content": ""}),
                            None,
                        );
                        http::sse_data(w, &first.to_string()).await?;
                    }
                    let delta = match chan {
                        Chan::Think => json!({"reasoning_content": text}),
                        Chan::Text => {
                            if !text.is_empty() {
                                acc.saw_text = true;
                            }
                            json!({"content": text})
                        }
                    };
                    let chunk = chunk_json(id, model, delta, None);
                    http::sse_data(w, &chunk.to_string()).await?;
                } else {
                    match chan {
                        Chan::Think => acc.reason.push_str(&text),
                        Chan::Text => {
                            if !text.is_empty() {
                                acc.saw_text = true;
                            }
                            acc.text.push_str(&text);
                        }
                    }
                }
            }
            Item::ToolCall {
                index,
                name,
                arguments,
            } => {
                let cid = acc.tool_id(index);
                if mode == ReplyMode::Stream {
                    if !*role_sent {
                        *role_sent = true;
                        let first = chunk_json(
                            id,
                            model,
                            json!({"role": "assistant", "content": ""}),
                            None,
                        );
                        http::sse_data(w, &first.to_string()).await?;
                    }
                    // pi 按 `index` 归并工具块(id 只作标识);一次性给全 name+arguments
                    // —— arguments 恒为合法 JSON 字符串(§3.3 约束 1)
                    let delta = json!({"tool_calls": [{
                        "index": index,
                        "id": cid,
                        "type": "function",
                        "function": {"name": name, "arguments": arguments},
                    }]});
                    let chunk = chunk_json(id, model, delta, None);
                    http::sse_data(w, &chunk.to_string()).await?;
                } else {
                    acc.tools.push((cid, name, arguments));
                }
            }
            // 畸形工具块:不发射工具调用(§3.3 约束 4),但**不静默**
            Item::Malformed { kind, raw } => {
                if protocol_error.is_none() {
                    *protocol_error = Some(kind);
                }
                owl_shared::log_warn!(
                    "chat",
                    "工具块畸形({kind};{}B) ⇒ 拒绝正常返回:{}",
                    raw.len(),
                    raw_for_log(&raw)
                );
            }
        }
    }
    Ok(())
}

// ============================================================================
// §3 `/tokenize`(G5③;契约见《设计》§3.7)
// ============================================================================

/// `/tokenize` 请求体(**最小面**)。
///
/// 与 `/v1/chat/completions` 不同,本端点 `deny_unknown_fields` **开着**:
/// 它是 owl 自有面(无 pi 兼容史要背),多传字段 = 调用方预期落空 ⇒ 响亮拒。
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TokenizeRequest {
    /// 回显用(不校验与本进程模型名一致 —— 单模型服务)
    model: Option<String>,
    /// 待编码文本(**必填**;本端点不做 messages 渲染)
    prompt: Option<String>,
    /// `raw`(缺省)= 纯文本编码;`chat` = 先套家族单轮包装
    mode: Option<String>,
    /// vLLM 同名字段:**只接 false/缺省** —— true = 响亮拒
    /// (本引擎编码恒 `add_special_tokens=false`;要家族包装用 `mode="chat"`)
    add_special_tokens: Option<bool>,
}

/// 请求 → `(text, chat_wrap, mode)` 的**纯校验**(不碰网络/引擎;可单测)
fn tokenize_plan(req: &TokenizeRequest) -> Result<(String, bool, &'static str), String> {
    let text = match req.prompt.as_deref() {
        Some(t) if !t.is_empty() => t.to_string(),
        _ => {
            return Err("prompt 必填且非空(messages 渲染未做 —— 需要时先自己渲染再送本端点)".into())
        }
    };
    let mode = req.mode.as_deref().unwrap_or("raw");
    let (chat_wrap, mode_canon) = match mode {
        "raw" => (false, "raw"),
        // 家族单轮包装(与裸文本提交同一律):问“这轮用户内容实际花多少 token”
        "chat" => (true, "chat"),
        other => return Err(format!("mode 只接 raw|chat,得到 {other:?}")),
    };
    if req.add_special_tokens == Some(true) {
        return Err(
            "add_special_tokens=true 未支持(本引擎编码恒不加特殊 token;要家族单轮包装用 mode=\"chat\")"
                .into(),
        );
    }
    Ok((text, chat_wrap, mode_canon))
}

/// `POST /tokenize`:校验 → 旁路引擎 tokenize → 回兼容形状的 JSON。
///
/// ⚠️ **延迟说明**:引擎 executor 单线程且“收件与泵不相交” ⇒ 本请求排在当前
/// turn 之后(生成期间调用会等到本轮结束)。毫秒级 CPU 工,单源真理优先。
pub(crate) async fn tokenize<W: tokio::io::AsyncWrite + Unpin>(
    w: &mut W,
    body: &[u8],
    tx: EngineClient,
) -> std::io::Result<()> {
    let req: TokenizeRequest = match serde_json::from_slice(body) {
        Ok(r) => r,
        Err(e) => return http::respond_json(w, 400, &error_json(format!("请求体非法: {e}"))).await,
    };
    let (text, chat_wrap, mode) = match tokenize_plan(&req) {
        Ok(v) => v,
        Err(e) => return http::respond_json(w, 400, &error_json(e)).await,
    };
    match tx.tokenize(text, chat_wrap).await {
        Ok(rep) => {
            http::respond_json(
                w,
                200,
                &json!({
                    "count": rep.tokens.len(),
                    "max_model_len": rep.max_context_length_tokens,
                    "tokens": rep.tokens,
                    "mode": mode,
                    "model": req.model,
                }),
            )
            .await
        }
        // 编码失败(显式上抛;不混淆“文本是空的”)
        Err(e) => http::respond_json(w, 400, &error_json(e)).await,
    }
}

/// 非流式 message(三通道聚合;pi 的 AssistantMessage 同形)
fn agg_message(acc: &Agg, tool_calls: usize) -> Value {
    let mut msg = json!({"role": "assistant", "content": acc.text});
    if !acc.reason.is_empty() {
        msg["reasoning_content"] = json!(acc.reason);
    }
    if tool_calls > 0 {
        let tcs: Vec<Value> = acc
            .tools
            .iter()
            .map(|(id, name, args)| {
                json!({"id": id, "type": "function",
                       "function": {"name": name, "arguments": args}})
            })
            .collect();
        msg["tool_calls"] = json!(tcs);
    }
    msg
}

/// 终态 usage 收口：prompt/cached 以引擎 `TurnStats` 为真值。
///
/// `Accepted`/`CachedTokens` 都是提交时的估值或校正帧，可能滞后；
/// 终态必须**精确覆盖**（尤其不能只取 max，否则估值高于真值时命中率虚高）。
fn apply_completed_usage(usage: &mut Usage, prompt_tokens: usize, cached_tokens: usize) {
    if prompt_tokens > 0 {
        usage.prompt = prompt_tokens;
    }
    usage.cached = cached_tokens;
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 终态 usage：cached 必须跟 TurnStats 精确一致,不能被更大的估值留住。
    #[test]
    fn completed_usage_overrides_cached_with_engine_truth() {
        let mut usage = Usage {
            prompt: 100,
            completion: 7,
            reasoning: 2,
            cached: 96,
        };
        apply_completed_usage(&mut usage, 120, 80);
        assert_eq!(usage.prompt, 120);
        assert_eq!(usage.cached, 80, "估值 96 > 真值 80 也必须覆盖");

        // 空 prompt（异常/占位）不得把已知 prompt 清零；cached 仍以终态为准。
        apply_completed_usage(&mut usage, 0, 0);
        assert_eq!(usage.prompt, 120);
        assert_eq!(usage.cached, 0);
    }

    fn req(msgs: Value) -> ChatRequest {
        serde_json::from_value(json!({"messages": msgs})).expect("parse")
    }

    /// **可删标记只认布尔**(前缀无感删除):非布尔 = 400,不许静默当真/当假
    #[test]
    fn owl_evict_must_be_bool() {
        let base = json!({"role":"user","content":[
            {"type":"text","text":"hi"},
            {"type":"image_url","image_url":{"url":"data:image/png;base64,AA=="}}
        ]});
        let plain = req(json!([base.clone()]));
        assert!(plain.validate().is_ok(), "无标记应通过");
        let mut with_flag = base.clone();
        with_flag["content"][1]["owl_evict"] = json!(true);
        let flagged = req(json!([with_flag]));
        assert!(flagged.validate().is_ok(), "布尔标记应通过");
        let mut bad = base.clone();
        bad["content"][1]["owl_evict"] = json!("yes");
        let bad = req(json!([bad]));
        let e = bad.validate().expect_err("非布尔必须结构化拒");
        assert!(e.contains("owl_evict"), "错误必须点名字段(得 {e})");
    }

    /// vLLM 同款:字符串 arguments → 对象;dict/array 原样;空串 → {}
    #[test]
    fn normalize_string_arguments_to_object() {
        let mut r = req(json!([{"role":"assistant","content":"","tool_calls":[
            {"id":"c1","type":"function","function":{"name":"bash","arguments":"{\"command\":\"ls\"}"}},
            {"id":"c2","type":"function","function":{"name":"f2","arguments":""}},
            {"id":"c3","type":"function","function":{"name":"f3","arguments":{"a":1}}}
        ]}]));
        r.validate().unwrap();
        r.normalize_tool_calls().unwrap();
        assert_eq!(
            r.messages[0]["tool_calls"][0]["function"]["arguments"]["command"],
            "ls"
        );
        assert_eq!(
            r.messages[0]["tool_calls"][1]["function"]["arguments"],
            json!({})
        );
        assert_eq!(
            r.messages[0]["tool_calls"][2]["function"]["arguments"],
            json!({"a": 1})
        );
    }

    /// 空 tool_calls 数组剔除(模板回普通 assistant 路径)
    #[test]
    fn normalize_drops_empty_tool_calls() {
        let mut r = req(json!([{"role":"assistant","content":"hi","tool_calls":[]}]));
        r.validate().unwrap();
        r.normalize_tool_calls().unwrap();
        assert!(r.messages[0].get("tool_calls").is_none(), "空数组应被剔除");
    }

    /// 坏 JSON / 非 function 类型 → 结构化拒绝(不静默)
    #[test]
    fn normalize_rejects_bad_shapes() {
        let r = req(json!([{"role":"assistant","content":"","tool_calls":[
            {"id":"c1","type":"function","function":{"name":"f","arguments":"{oops"}}]}]));
        assert!(r.validate().is_err(), "坏 JSON 应被 validate 拒");

        let mut r = req(json!([{"role":"assistant","content":"","tool_calls":[
            {"id":"c1","type":"custom","function":{"name":"f","arguments":{}}}]}]));
        assert!(r.normalize_tool_calls().is_err(), "非 function 类型应被拒");
    }

    /// 采样参数/未知字段 → 告警条目(AGT-06 后温度/停止串已真生效;
    /// 告警只余**未知字段**,不许静默丢弃)
    #[test]
    fn warnings_surface_only_unknown_fields() {
        let r: ChatRequest = serde_json::from_value(json!({
            "messages":[{"role":"user","content":"hi"}],
            "temperature": 0.7, "stop": ["x"], "seed": 1}))
        .expect("parse");
        r.validate().unwrap();
        assert!(
            r.warnings().is_empty(),
            "已生效参数不该再告警:{:?}",
            r.warnings()
        );
        let r: ChatRequest = serde_json::from_value(json!({
            "messages":[{"role":"user","content":"hi"}],
            "presence_penalty": 1.5,
            "frequency_penalty": 0.25,
            "repetition_penalty": 1.05}))
        .expect("parse");
        assert!(
            r.warnings().is_empty(),
            "vLLM 全局惩罚字段已生效，不该再告警:{:?}",
            r.warnings()
        );
        let o = r.sampler_override().expect("惩罚字段应产生采样覆写");
        assert_eq!(o.presence, Some(1.5));
        assert_eq!(o.frequency, Some(0.25));
        assert_eq!(o.rep, Some(1.05));
        let r: ChatRequest = serde_json::from_value(json!({
            "messages":[{"role":"user","content":"hi"}],
            "unknown_knob": 1}))
        .expect("parse");
        assert_eq!(r.warnings().len(), 1, "未知字段必须可见");
    }

    /// AGT-06:采样覆写只带请求出现的字段(未带 = 继承引擎档位)
    #[test]
    fn sampler_override_partial() {
        let r: ChatRequest = serde_json::from_value(json!({
            "messages":[{"role":"user","content":"hi"}]}))
        .expect("parse");
        assert!(r.sampler_override().is_none(), "未带采样参数 ⇒ 无覆写");
        let r: ChatRequest = serde_json::from_value(json!({
            "messages":[{"role":"user","content":"hi"}], "temperature": 0.0}))
        .expect("parse");
        let o = r.sampler_override().expect("有覆写");
        assert_eq!(o.temp, Some(0.0));
        assert_eq!(o.topk, None);
        assert_eq!(o.topp, None);
    }

    #[test]
    fn non_thinking_sampler_preset_and_request_override() {
        use owl_shared::config::SamplingPreset;
        let preset = SamplingPreset {
            temp: 0.7,
            topk: 20,
            topp: 0.8,
            rep_penalty: 1.0,
            frequency_penalty: 0.0,
            presence_penalty: 1.5,
        };
        let r: ChatRequest = serde_json::from_value(json!({
            "messages":[{"role":"user","content":"hi"}]}))
        .expect("parse");
        assert!(r.sampler_override_for(true, Some(&preset)).is_none(), "思考模式保持引擎缺省");
        let o = r.sampler_override_for(false, Some(&preset)).expect("非思考模式应用预设");
        assert_eq!((o.temp, o.topk, o.topp), (Some(0.7), Some(20), Some(0.8)));
        assert_eq!((o.rep, o.frequency, o.presence), (Some(1.0), Some(0.0), Some(1.5)));

        // 请求显式字段覆盖预设，其余仍继承预设
        let r: ChatRequest = serde_json::from_value(json!({
            "messages":[{"role":"user","content":"hi"}], "temperature": 0.0}))
        .expect("parse");
        let o = r.sampler_override_for(false, Some(&preset)).expect("预设 + 请求覆盖");
        assert_eq!(o.temp, Some(0.0));
        assert_eq!(o.presence, Some(1.5));
    }

    /// AGT-06:stop 两形态(string / array)+ 非法形态结构化拒
    #[test]
    fn stop_strings_shapes() {
        let r: ChatRequest = serde_json::from_value(json!({
            "messages":[{"role":"user","content":"hi"}], "stop": "\n\n"}))
        .expect("parse");
        assert_eq!(r.stop_strings().unwrap(), vec!["\n\n".to_string()]);
        let r: ChatRequest = serde_json::from_value(json!({
            "messages":[{"role":"user","content":"hi"}], "stop": ["a", "b"]}))
        .expect("parse");
        assert_eq!(
            r.stop_strings().unwrap(),
            vec!["a".to_string(), "b".to_string()]
        );
        let r: ChatRequest = serde_json::from_value(json!({
            "messages":[{"role":"user","content":"hi"}], "stop": [1, 2]}))
        .expect("parse");
        assert!(r.stop_strings().is_err(), "非字符串元素应被拒");
        let r: ChatRequest = serde_json::from_value(json!({
            "messages":[{"role":"user","content":"hi"}], "stop": 7}))
        .expect("parse");
        assert!(r.stop_strings().is_err(), "非 string/array 应被拒");
    }

    /// max_tokens 夹紧(上限来自 [agent]) + enable_thinking 取值
    #[test]
    fn max_new_clamp_and_thinking_flag() {
        let agent = AgentCfg::default();
        let r: ChatRequest = serde_json::from_value(json!({
            "messages":[{"role":"user","content":"x"}], "max_tokens": 32000}))
        .expect("parse");
        assert_eq!(r.max_new(&agent), (agent.max_generation_length, true));
        let r: ChatRequest = serde_json::from_value(json!({
            "messages":[{"role":"user","content":"x"}]}))
        .expect("parse");
        assert_eq!(r.max_new(&agent), (agent.max_generation_length, false));
        // `defaults` = `chat_template.toml`（模板变量；空表 = 无文件）
        let none = serde_json::Map::new();
        let r: ChatRequest = serde_json::from_value(json!({
            "messages":[{"role":"user","content":"x"}],
            "chat_template_kwargs": {"enable_thinking": false}}))
        .expect("parse");
        assert!(!r.enable_thinking(&none, false));
        // `reasoning_effort=none/off` 与模板同口径：splitter 也必须按关思考启动
        for off in ["none", "off", "NONE", "Off"] {
            let r: ChatRequest = serde_json::from_value(json!({
                "messages":[{"role":"user","content":"x"}],
                "reasoning_effort": off}))
            .expect("parse");
            assert!(
                !r.enable_thinking(&none, false),
                "reasoning_effort={off} 应关思考"
            );
        }
        let r: ChatRequest = serde_json::from_value(json!({
            "messages":[{"role":"user","content":"x"}],
            "reasoning_effort": "high"}))
        .expect("parse");
        assert!(
            r.enable_thinking(&none, false),
            "reasoning_effort=high 应开思考"
        );
        // 显式 enable_thinking 覆盖 reasoning_effort
        let r: ChatRequest = serde_json::from_value(json!({
            "messages":[{"role":"user","content":"x"}],
            "reasoning_effort": "none",
            "chat_template_kwargs": {"enable_thinking": true}}))
        .expect("parse");
        assert!(
            r.enable_thinking(&none, false),
            "显式 enable_thinking=true 应优先"
        );

        // **顶层 `think` 是别名**（2026-11-27：以前被静默忽略，进了 extra 没人读）
        for (body, want, why) in [
            (json!({"think": false}), false, "think=false 必须关思考"),
            (json!({"think": true}), true, "think=true 必须开思考"),
            (
                json!({"think": false, "reasoning_effort": "high"}),
                false,
                "think 优先于 reasoning_effort 派生",
            ),
            (
                json!({"think": false, "chat_template_kwargs": {"enable_thinking": true}}),
                true,
                "显式 kwargs 优先于 think 别名",
            ),
        ] {
            let mut v = json!({"messages":[{"role":"user","content":"x"}]});
            for (k, x) in body.as_object().unwrap() {
                v[k] = x.clone();
            }
            let r: ChatRequest = serde_json::from_value(v).expect("parse");
            assert_eq!(r.enable_thinking(&none, false), want, "{why}");
        }
        // 文件缺省（defaults）**不能**压过请求的 think
        let mut d = serde_json::Map::new();
        d.insert("enable_thinking".into(), json!(true));
        let r: ChatRequest = serde_json::from_value(
            json!({"messages":[{"role":"user","content":"x"}], "think": false}),
        )
        .expect("parse");
        assert!(!r.enable_thinking(&d, false), "请求 think 覆盖文件缺省");

        // **模板变量文件**（2026-11-16）：文件缺省 < 请求
        let mut defaults = serde_json::Map::new();
        defaults.insert("auto_disable_thinking_with_tools".into(), json!(true));
        defaults.insert("reasoning_effort".into(), json!("none"));
        let r: ChatRequest = serde_json::from_value(json!({
            "messages":[{"role":"user","content":"x"}], "tools": [{"type":"function","function":{"name":"f"}}]
        })).expect("parse");
        assert!(
            !r.enable_thinking(&defaults, true),
            "文件里的 reasoning_effort=none / auto_disable+tools 都要落到 splitter"
        );
        let r: ChatRequest = serde_json::from_value(json!({
            "messages":[{"role":"user","content":"x"}],
            "reasoning_effort": "high"}))
        .expect("parse");
        assert!(r.enable_thinking(&defaults, false), "请求档位覆盖文件缺省");

        // vLLM 同款归一化：reasoning_effort 必须同步派生 enable_thinking
        let r: ChatRequest = serde_json::from_value(json!({
            "messages":[{"role":"user","content":"x"}],
            "reasoning_effort": "none"}))
        .expect("parse");
        let kw = r.effective_template_kwargs(&none);
        assert_eq!(
            kw.get("reasoning_effort"),
            Some(&json!("off")),
            "vLLM renderer 同款：none 归一成 Qwen4 模板认得的 off"
        );
        assert_eq!(kw.get("enable_thinking"), Some(&json!(false)));
        let r: ChatRequest = serde_json::from_value(json!({
            "messages":[{"role":"user","content":"x"}],
            "reasoning_effort": "high"}))
        .expect("parse");
        assert_eq!(
            r.effective_template_kwargs(&none).get("enable_thinking"),
            Some(&json!(true))
        );
        // 显式 enable_thinking 不被派生值覆盖(与 vLLM build_chat_params 一致)
        let r: ChatRequest = serde_json::from_value(json!({
            "messages":[{"role":"user","content":"x"}],
            "reasoning_effort": "none",
            "chat_template_kwargs": {"enable_thinking": true}}))
        .expect("parse");
        assert_eq!(
            r.effective_template_kwargs(&none).get("enable_thinking"),
            Some(&json!(true))
        );
        // 文件缺省的 merge：请求 kwargs 覆盖同名键
        let mut file_high = serde_json::Map::new();
        file_high.insert("reasoning_effort".into(), json!("high"));
        assert_eq!(
            r.effective_template_kwargs(&file_high)
                .get("reasoning_effort"),
            Some(&json!("off")),
            "请求里的 reasoning_effort 覆盖文件值"
        );
        assert_eq!(
            r.effective_template_kwargs(&file_high)
                .get("enable_thinking"),
            Some(&json!(true)),
            "请求显式 enable_thinking 覆盖文件"
        );

        // Qwen4 原生控制：chat_template_kwargs.thinking 是 enable_thinking 别名，
        // 且 thinking 优先于 enable_thinking（vLLM Qwen4Parser/Renderer 同口径）。
        let r: ChatRequest = serde_json::from_value(json!({
            "messages":[{"role":"user","content":"x"}],
            "chat_template_kwargs": {"thinking": false}}))
        .expect("parse");
        assert!(!r.enable_thinking(&none, false), "thinking=false 应关思考");
        let kw = r.effective_template_kwargs(&none);
        assert!(kw.get("thinking").is_none(), "别名归一到 enable_thinking 后移除");
        assert_eq!(kw.get("enable_thinking"), Some(&json!(false)));

        let r: ChatRequest = serde_json::from_value(json!({
            "messages":[{"role":"user","content":"x"}],
            "chat_template_kwargs": {"thinking": false, "enable_thinking": true}}))
        .expect("parse");
        assert!(!r.enable_thinking(&none, false), "thinking 优先于 enable_thinking");
        assert_eq!(
            r.effective_template_kwargs(&none).get("enable_thinking"),
            Some(&json!(false))
        );

        // [agent] 定制上限生效(配置面唯一旋钮)
        let agent = AgentCfg {
            max_generation_length: 32768,
            ..AgentCfg::default()
        };
        let r: ChatRequest = serde_json::from_value(json!({
            "messages":[{"role":"user","content":"x"}], "max_tokens": 40000}))
        .expect("parse");
        assert_eq!(r.max_new(&agent), (32768, true));
        // 请求**没给** max_tokens ⇒ 就用本档上限（不是某个历史常量），且不算夹紧
        let r: ChatRequest = serde_json::from_value(json!({
            "messages":[{"role":"user","content":"x"}]}))
        .expect("parse");
        assert_eq!(
            r.max_new(&agent),
            (agent.max_generation_length, false),
            "缺省 = 上限定档；旧断言写死 2048（历史缺省）已过期"
        );
    }

    /// **上下文溢出归一化**(wire 契约;设计 §3.6 挂账项)。
    ///
    /// pi 的 `isContextOverflow()` **只看报文文本**与它的 `OVERFLOW_PATTERNS`
    /// 做正则匹配(两轮门 `explicitOverflow`/`assistantUsageMatchesProjection`
    /// 都只要报文命中)⇒ 引擎的中文"超预算"必须带上词表里的规范短语,否则
    /// pi 把它当**普通 400** 原样展示、**不触发自动 compaction**。
    /// 词表 = pi-ai bundle 实测(2026-10-15;改短语就同步改这里 + 复核 bundle)。
    #[test]
    fn budget_reject_is_normalized_for_pi_compaction() {
        const PI_OVERFLOW_PATTERNS: &[&str] = &[
            "prompt (is )?too long",
            "prompt exceeds max length",
            "request_too_large",
            "input is too long for requested model",
            "exceeds the context window",
            "exceeds .* maximum context length",
        ];
        // ① 短语必须**逐字**在词表里
        assert!(
            PI_OVERFLOW_PATTERNS.contains(&OVERFLOW_PHRASE),
            "OVERFLOW_PHRASE {OVERFLOW_PHRASE:?} 不在 pi 词表里"
        );
        // ② 引擎原诊断保留 + code 落位(绝不静默改写)
        let raw = "submit: prompt 27584 + 生成 8192 超预算 32768";
        let body = error_json_for_reject(raw.to_string());
        let msg = body["error"]["message"].as_str().expect("message");
        assert!(msg.starts_with(raw), "原诊断须保留: {msg}");
        assert!(msg.contains(OVERFLOW_PHRASE), "{msg}");
        assert_eq!(body["error"]["code"], "context_length_exceeded");
        // ③ 非预算拒绝不动(无 code、报文原样)
        let plain = error_json_for_reject("messages 为空".into());
        assert!(plain["error"].get("code").is_none());
        assert_eq!(plain["error"]["message"], "messages 为空");
    }

    /// **G5③ `/tokenize` 纯校验面**:两模式 + 三类响亮拒(不静默回缺省)
    #[test]
    fn tokenize_plan_modes_and_rejects() {
        let plan = |j: &str| {
            let req: TokenizeRequest = serde_json::from_str(j).expect("请求体应可解析");
            tokenize_plan(&req)
        };
        assert_eq!(
            plan(r#"{"prompt":"你好"}"#).unwrap(),
            ("你好".into(), false, "raw")
        );
        assert_eq!(
            plan(r#"{"prompt":"你好","mode":"chat"}"#).unwrap(),
            ("你好".into(), true, "chat")
        );
        assert!(
            plan(r#"{"prompt":"你好","add_special_tokens":false}"#).is_ok(),
            "false 可接"
        );
        assert!(
            plan(r#"{"prompt":""}"#)
                .unwrap_err()
                .contains("prompt 必填"),
            "空 prompt 拒"
        );
        assert!(
            plan(r#"{"mode":"chat"}"#)
                .unwrap_err()
                .contains("prompt 必填"),
            "缺 prompt 拒"
        );
        assert!(plan(r#"{"prompt":"x","mode":"tokens"}"#)
            .unwrap_err()
            .contains("raw|chat"));
        assert!(plan(r#"{"prompt":"x","add_special_tokens":true}"#)
            .unwrap_err()
            .contains("add_special_tokens=true 未支持"));
        // 未知字段:本端点开着 deny_unknown_fields(自有面,不背兼容史)
        assert!(serde_json::from_str::<TokenizeRequest>(r#"{"prompt":"x","nope":1}"#).is_err());
    }
}

#[cfg(test)]
mod admission_tests {
    use super::retry_after_secs;
    use owl_engine::turn::AdmissionReject;

    /// **协议面只认结构**（2026-11-16 P3）：退避秒数来自 `retry_in_ms`，
    /// 与错误串的写法无关 —— 以前解析 `admission:<code> retry_ms=<n>`，改一个
    /// 字就静默改变 HTTP 语义。
    #[test]
    fn retry_after_comes_from_structured_estimate() {
        let r = |ms| AdmissionReject::new("no_memory", ms, "在飞 8 已达上限 8");
        assert_eq!(retry_after_secs(&r(Some(12_000))), 12);
        assert_eq!(retry_after_secs(&r(Some(200))), 1, "不足 1s 夹到 1");
        assert_eq!(retry_after_secs(&r(Some(999_999))), 30, "封顶 30");
        assert_eq!(retry_after_secs(&r(None)), 5, "无建议值 = 5s 保守");
    }

    /// 结构化拒绝的显示串保持旧口径（日志/既有断言不动），服务面不再解析它。
    #[test]
    fn display_keeps_the_legacy_wire_for_logs() {
        assert_eq!(
            AdmissionReject::new("no_slot", Some(137), "在飞 8 已达上限 8").to_string(),
            "admission:no_slot retry_ms=137 —— 在飞 8 已达上限 8"
        );
        assert_eq!(
            AdmissionReject::new("no_memory", None, "工作集不够").to_string(),
            "admission:no_memory 工作集不够"
        );
        assert_eq!(
            AdmissionReject::new("queue_timeout", Some(900), "").to_string(),
            "admission:queue_timeout retry_ms=900"
        );
    }

    /// `TurnError` 只在**产生点**决定"是不是准入拒绝"；显示串同源。
    #[test]
    fn turn_error_carries_reject_only_when_structured() {
        let plain = owl_engine::turn::TurnError::new("submit: 空 prompt");
        assert!(plain.reject().is_none());
        assert_eq!(plain.to_string(), "submit: 空 prompt");
        let rejected = owl_engine::turn::TurnError::rejected(AdmissionReject::new(
            "no_memory",
            Some(1000),
            "池满",
        ));
        assert_eq!(rejected.reject().map(|r| r.code()), Some("no_memory"));
        assert!(rejected.to_string().starts_with("admission:no_memory"));
    }
}

#[cfg(test)]
mod turn_slot_tests {
    use super::{acquire_turn_slot, GateReject};
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    fn gate_with_one_free() -> (
        Arc<tokio::sync::Semaphore>,
        tokio::sync::OwnedSemaphorePermit,
    ) {
        let gate = Arc::new(tokio::sync::Semaphore::new(1));
        let held = gate.clone().try_acquire_owned().expect("测试占位");
        (gate, held)
    }

    /// **reject 档不等**：并发位满 ⇒ 立即 `no_slot`，而不是在 HTTP 层无限等。
    #[tokio::test]
    async fn reject_mode_fails_fast() {
        let (gate, _held) = gate_with_one_free();
        let t0 = Instant::now();
        assert_eq!(
            acquire_turn_slot(&gate, None).await.map(|_| ()),
            Err(GateReject::NoSlot)
        );
        assert!(t0.elapsed() < Duration::from_millis(50));
    }

    /// `queue:0` = 不等，但错误码必须是 `queue_timeout`（与 `reject` 可区分）。
    #[tokio::test]
    async fn queue_zero_is_a_zero_wait_timeout() {
        let (gate, _held) = gate_with_one_free();
        assert_eq!(
            acquire_turn_slot(&gate, Some(0)).await.map(|_| ()),
            Err(GateReject::QueueTimeout { waited_ms: 0 })
        );
    }

    /// **queue:<ms> 有界**：位一直不释放 ⇒ 到预算即返回，不挂到客户端超时。
    #[tokio::test]
    async fn queue_mode_times_out_at_budget() {
        let (gate, _held) = gate_with_one_free();
        let t0 = Instant::now();
        assert_eq!(
            acquire_turn_slot(&gate, Some(25)).await.map(|_| ()),
            Err(GateReject::QueueTimeout { waited_ms: 25 })
        );
        assert!(t0.elapsed() >= Duration::from_millis(20));
    }

    /// **queue:<ms> 在释放后拿到位**：等待不是“到点前的忙等”，也不吞 permit。
    #[tokio::test]
    async fn queue_mode_acquires_when_slot_is_released() {
        let (gate, held) = gate_with_one_free();
        let release = tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(15)).await;
            drop(held);
        });
        let permit = acquire_turn_slot(&gate, Some(1000))
            .await
            .expect("应在预算内拿到位");
        assert_eq!(gate.available_permits(), 0, "拿到后不得仍留空位");
        drop(permit);
        assert_eq!(gate.available_permits(), 1);
        release.await.expect("释放任务");
    }

    /// 收摊（信号量关闭）与满员分开报告，服务面据此回 503。
    #[tokio::test]
    async fn closed_gate_is_distinct_from_full() {
        let gate = Arc::new(tokio::sync::Semaphore::new(1));
        gate.close();
        assert_eq!(
            acquire_turn_slot(&gate, None).await.map(|_| ()),
            Err(GateReject::Closed)
        );
        assert_eq!(
            acquire_turn_slot(&gate, Some(10)).await.map(|_| ()),
            Err(GateReject::Closed)
        );
    }
}

#[cfg(test)]
mod multipart_text_tests {
    use super::ChatRequest;
    use serde_json::{json, Value};

    fn req(messages: Value) -> ChatRequest {
        serde_json::from_value(json!({"messages": messages})).expect("请求解析")
    }

    /// 只吃 user 数组 text part 的尾部空白；正文、图片、标记、非 user 全不动。
    #[test]
    fn multipart_text_normalization_trims_trailing_whitespace_only() {
        let mut r = req(json!([
            {"role": "system", "content": [{"type": "text", "text": "sys \n"}]},
            {"role": "user", "content": "plain string  "},
            {"role": "user", "content": [{"type": "text", "text": "single \n"}]},
            {"role": "user", "content": [
                {"type": "text", "text": "a \n"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA"}, "owl_evict": true},
                {"type": "text", "text": "b\t\n"}
            ]},
            {"role": "assistant", "content": [{"type": "text", "text": "asst \n"}]}
        ]));
        assert_eq!(r.normalize_multipart_text(), 3);
        assert_eq!(r.messages[0]["content"][0]["text"], "sys \n", "system 不动");
        assert_eq!(r.messages[1]["content"], "plain string  ", "string 不动");
        assert_eq!(
            r.messages[2]["content"][0]["text"], "single",
            "尾部空白吃掉"
        );
        assert_eq!(r.messages[3]["content"][0]["text"], "a", "正文保留");
        assert_eq!(r.messages[3]["content"][2]["text"], "b", "tab/换行一起吃掉");
        assert_eq!(r.messages[3]["content"][1]["owl_evict"], true, "标记保留");
        assert_eq!(
            r.messages[3]["content"][1]["image_url"]["url"], "data:image/png;base64,AA",
            "image 原样"
        );
        assert_eq!(
            r.messages[4]["content"][0]["text"], "asst \n",
            "assistant 不动"
        );
        let snapshot = r.messages.clone();
        assert_eq!(r.normalize_multipart_text(), 0, "幂等");
        assert_eq!(snapshot, r.messages, "第二次调用零变化");
    }

    /// 有图/删图两种形态在渲染前归一到同一 text body，不再依赖恢复分隔符。
    #[test]
    fn image_and_removed_image_render_same_text_body() {
        let mut with_image = req(json!([
            {"role": "user", "content": [
                {"type": "text", "text": "screen \n"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA"}, "owl_evict": true}
            ]}
        ]));
        let mut without_image = req(json!([
            {"role": "user", "content": [{"type": "text", "text": "screen \n"}]}
        ]));
        with_image.normalize_multipart_text();
        without_image.normalize_multipart_text();
        assert_eq!(with_image.messages[0]["content"][0]["text"], "screen");
        assert_eq!(without_image.messages[0]["content"][0]["text"], "screen");
    }

    /// 显式 owl_evict 优先；缺省时由服务端档位决定（不再猜客户端文案）。
    #[test]
    fn missing_owl_evict_uses_server_default() {
        let png = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR42mP4z8AAAAMBAQD3A0FDAAAAAElFTkSuQmCC";
        let r = req(json!([{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": png}}
        ]}]));
        assert!(
            r.images(64, true).expect("图像预处理")[0].evict,
            "档位开 ⇒ 缺省可删"
        );
        assert!(
            !r.images(64, false).expect("图像预处理")[0].evict,
            "档位关 ⇒ 缺省不删"
        );

        let r = req(json!([{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": png}, "owl_evict": false}
        ]}]));
        assert!(
            !r.images(64, true).expect("图像预处理")[0].evict,
            "显式 false 必须覆盖档位"
        );
    }

    /// 纯文本多段 content 的规范化是确定性的：同输入两次结果一致。
    #[test]
    fn normalization_is_deterministic_for_cache() {
        let msg = json!([{"role": "user", "content": [
            {"type": "text", "text": "x \n"},
            {"type": "text", "text": "y\t"}
        ]}]);
        let mut a = req(msg.clone());
        let mut b = req(msg);
        a.normalize_multipart_text();
        b.normalize_multipart_text();
        assert_eq!(a.messages, b.messages);
        assert_eq!(a.messages[0]["content"][0]["text"], "x");
        assert_eq!(a.messages[0]["content"][1]["text"], "y");
    }
}
