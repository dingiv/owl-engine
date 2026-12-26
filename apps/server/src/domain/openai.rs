//! **OpenAI 协议 DTO / wire 形状（domain）**。
//!
//! 请求校验、stop/sampler 映射、会话 id、JSON 响应构造、tokenize 请求校验，
//! 以及流式/聚合共享的 `ReplyMode`/`Usage`/`Agg`。纯数据/纯函数为主；
//! 不依赖 HTTP 帧，也不持有 `EngineClient`。
//!
//! 注：`dump_request`（原始请求落盘）暂住本文件，后续可下沉 `service`。

use std::io::Write;

use serde::Deserialize;
use serde_json::{json, Map, Value};

use owl_engine::TurnSampler;

use crate::config::AgentCfg;

// ============================================================================

/// 允许的 role(其余 = 400;不静默)
const ROLES: [&str; 5] = ["system", "developer", "user", "assistant", "tool"];

/// `stop` 串个数/长度上限(病态保护;超限 = 400 而非静默截断)
const MAX_STOP_SEQS: usize = 8;
const MAX_STOP_LEN: usize = 256;

#[derive(Deserialize)]
pub struct ChatRequest {
    #[serde(default)]
    pub model: Option<String>,
    /// **原样透传**给模板渲染器(单一权威:不做二次编码 ⇒ 不丢字段)
    pub messages: Vec<Value>,
    #[serde(default)]
    pub max_tokens: Option<usize>,
    #[serde(default)]
    pub stream: bool,
    /// 流式 usage 开关(OpenAI 约定 `stream_options.include_usage`)
    #[serde(default)]
    pub stream_options: Option<StreamOptions>,
    /// OpenAI 兼容扩展(部分实现通用):忽略 EOS,强制生成满 `max_tokens`
    /// —— **测速口径**(decode 吞吐要在足量生成上测)
    #[serde(default)]
    pub ignore_eos: bool,
    /// 工具声明(原样进模板 `# Tools` 块;`[]` 空数组合法)
    #[serde(default)]
    pub tools: Option<Vec<Value>>,
    /// 模板变量(pi `/thinking` 档走这里:`enable_thinking`/`preserve_thinking`)
    #[serde(default)]
    pub chat_template_kwargs: Option<Map<String, Value>>,
    /// **思考开关的便捷别名**（= `chat_template_kwargs.enable_thinking`）。
    ///
    /// 这个字段一直出现在本项目的运行手册/测速脚本里，但 2026-11-27 之前
    /// **被静默忽略**（进了 `extra` 却没人读）—— 现按别名生效，优先级：
    /// `chat_template_kwargs.enable_thinking` > `think` > `reasoning_effort` 派生
    /// > 模板文件缺省。
    #[serde(default)]
    pub think: Option<bool>,
    #[serde(default)]
    pub tool_choice: Option<Value>,
    // ── 采样参数(AGT-06:逐请求生效,接引擎 per-turn 采样面)──
    #[serde(default)]
    pub temperature: Option<f64>,
    #[serde(default)]
    pub top_p: Option<f64>,
    #[serde(default)]
    pub top_k: Option<u32>,
    /// OpenAI/vLLM 同名全局惩罚（此前收下但未生效；现逐请求生效）
    #[serde(default)]
    pub repetition_penalty: Option<f64>,
    #[serde(default)]
    pub frequency_penalty: Option<f64>,
    #[serde(default)]
    pub presence_penalty: Option<f64>,
    #[serde(default)]
    pub stop: Option<Value>,
    #[serde(default)]
    pub seed: Option<i64>,
    /// 思考档位(OpenAI 同名协议值;**直通模板** `reasoning_effort`,
    /// 模板自持值域 none/low/medium/high/xhigh…;AGT-07)
    #[serde(default)]
    pub reasoning_effort: Option<String>,
    /// **会话键（2026-12-17 接线）**：任意字符串；同键跨请求 = 引擎侧同一会话。
    ///
    /// 之前只在模块注释里承诺、**代码从未解析**（`service::chat` 恒传
    /// `session=None`）⇒ 引擎只能拿 prompt 内容的最长公共前缀猜"这是哪条
    /// 对话"。两条不同对话共享长头（同一模板/同一 system 提示）时就会绑错
    /// 会话，连带别人的 GDN 行/快照/草稿链一起复用（现场：pi 会话答出 gear
    /// 的身份）。现在把身份通道真正打开：给了键就用键，没给仍走内容身份
    /// （引擎侧另有"历史必须是真前缀"的严格守卫）。
    #[serde(default)]
    pub session: Option<Value>,
    /// OpenAI 同名扩展（部分客户端用来标用户/会话）；`session` 缺省时作会话键
    #[serde(default)]
    pub user: Option<String>,
    /// 未识别字段(关键项拒启/次要项告警 —— 见 [`Self::validate`]/[`Self::warnings`])
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

impl ChatRequest {
    /// 会话键 → 引擎 `u64`（字符串原样哈希；数字原样；无键 = `None` 走内容身份）。
    ///
    /// 哈希用 FNV-1a 64：纯本地、无依赖、稳定（跨进程/跨重启同键同 id）。
    pub fn session_key(&self) -> Option<u64> {
        let raw: String = match (&self.session, &self.user) {
            (Some(Value::String(s)), _) if !s.is_empty() => s.clone(),
            (Some(Value::Number(n)), _) => n.to_string(),
            (None, Some(u)) if !u.is_empty() => format!("user:{u}"),
            _ => return None,
        };
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for b in raw.as_bytes() {
            h ^= *b as u64;
            h = h.wrapping_mul(0x100_0000_01b3);
        }
        // 0 保留给"无身份"语义（引擎 `session: Option`），避免撞上天真值
        Some(if h == 0 { 1 } else { h })
    }
}

#[derive(Deserialize)]
pub struct StreamOptions {
    #[serde(default)]
    pub include_usage: bool,
}

/// 视频块：社区口径 = `{"type":"video_url","video_url":{"url":…}}`
/// （vLLM/SGLang 一致）；`{"type":"video","video":…}` 作兼容别名。
pub(crate) fn is_video_part(p: &Value) -> bool {
    matches!(
        p.get("type").and_then(Value::as_str),
        Some("video") | Some("video_url")
    ) || p.get("video_url").is_some()
        || p.get("video").is_some()
}

/// 视频块的 URL（两种载荷形态都认）
fn video_url_of(p: &Value) -> Option<&str> {
    p.get("video_url")
        .and_then(|v| v.get("url"))
        .and_then(Value::as_str)
        .or_else(|| p.get("video").and_then(Value::as_str))
        .or_else(|| {
            p.get("video")
                .and_then(|v| v.get("url"))
                .and_then(Value::as_str)
        })
}

fn is_image_part(p: &Value) -> bool {
    p.get("type").and_then(Value::as_str) == Some("image")
        || p.get("type").and_then(Value::as_str) == Some("image_url")
        || p.get("image_url").is_some()
}

fn is_text_part(p: &Value) -> bool {
    !is_image_part(p) && p.get("text").is_some()
}

impl ChatRequest {
    /// 结构校验:非法 → 400(不静默、不猜)
    pub fn validate(&self) -> Result<(), String> {
        if self.messages.is_empty() {
            return Err("messages 为空".into());
        }
        for (i, m) in self.messages.iter().enumerate() {
            let role = m
                .get("role")
                .and_then(|r| r.as_str())
                .ok_or_else(|| format!("messages[{i}].role 缺失或非字符串"))?;
            if !ROLES.contains(&role) {
                return Err(format!("messages[{i}].role 不认识:{role:?}"));
            }
            if role == "tool" && m.get("tool_call_id").and_then(|v| v.as_str()).is_none() {
                return Err(format!("messages[{i}]:role=tool 必须带 tool_call_id"));
            }
            // **视频输入面(V6;2026-12-15)**:与图像同纪律 —— 只接 data URL,
            // `fps`/`max_frames` 可选且必须为正数（真正的解码错误在
            // `ChatRequest::videos` 报，那里有 ffprobe 的事实）。
            if let Some(arr) = m.get("content").and_then(|c| c.as_array()) {
                for (j, part) in arr.iter().enumerate() {
                    if is_video_part(part) {
                        let url = video_url_of(part).ok_or_else(|| {
                            format!("messages[{i}].content[{j}].video_url.url 缺失或非字符串")
                        })?;
                        if !url.starts_with("data:video/") {
                            return Err(format!(
                                "messages[{i}].content[{j}]:视频 URL 只支持 data:video/...;base64(暂不支持 http/本地路径)"
                            ));
                        }
                        if let Some(f) = part.get("fps") {
                            if !(f.is_number() && f.as_f64().is_some_and(|x| x > 0.0)) {
                                return Err(format!(
                                    "messages[{i}].content[{j}].fps 必须是正数(得 {f})"
                                ));
                            }
                        }
                        if let Some(n) = part.get("max_frames") {
                            if !(n.is_u64() && n.as_u64().is_some_and(|x| x >= 2)) {
                                return Err(format!(
                                    "messages[{i}].content[{j}].max_frames 必须是 >=2 的整数(得 {n})"
                                ));
                            }
                        }
                    }
                }
                for (j, part) in arr.iter().enumerate() {
                    let is_image = part.get("type").and_then(|t| t.as_str()) == Some("image_url")
                        || part.get("image_url").is_some();
                    if is_image {
                        let url = part
                            .get("image_url")
                            .and_then(|v| v.get("url"))
                            .and_then(|v| v.as_str())
                            .ok_or_else(|| {
                                format!("messages[{i}].content[{j}].image_url.url 缺失或非字符串")
                            })?;
                        if !url.starts_with("data:") {
                            return Err(format!(
                                "messages[{i}].content[{j}]:图像 URL 只支持 data:image/...;base64(暂不支持 http)"
                            ));
                        }
                        // **可删标记**(前缀无感删除;2026-10-23):只认布尔
                        // (非布尔 = 协议错,必须在受理前结构化拒,不许静默当真)
                        if let Some(v) = part.get("owl_evict") {
                            if !v.is_boolean() && !v.is_null() {
                                return Err(format!(
                                    "messages[{i}].content[{j}].owl_evict 必须是布尔值(得 {v})"
                                ));
                            }
                        }
                    }
                }
            }
            if let Some(tcs) = m.get("tool_calls") {
                if role != "assistant" {
                    return Err(format!("messages[{i}]:仅 assistant 可带 tool_calls"));
                }
                let arr = tcs
                    .as_array()
                    .ok_or_else(|| format!("messages[{i}].tool_calls 必须是数组"))?;
                for (j, tc) in arr.iter().enumerate() {
                    let fd = format!("messages[{i}].tool_calls[{j}]");
                    if tc.get("id").and_then(|v| v.as_str()).is_none() {
                        return Err(format!("{fd}.id 缺失"));
                    }
                    let f = tc
                        .get("function")
                        .ok_or_else(|| format!("{fd}.function 缺失"))?;
                    if f.get("name").and_then(|v| v.as_str()).is_none() {
                        return Err(format!("{fd}.function.name 缺失"));
                    }
                    // arguments:OpenAI 协议 = JSON 字符串(vLLM 亦收 dict,见 normalize)
                    match f.get("arguments") {
                        Some(Value::String(s)) => {
                            // 空串 = 无参调用(vLLM 归一为 {};此处只放行,不解析)
                            if !s.trim().is_empty() {
                                serde_json::from_str::<Value>(s).map_err(|e| {
                                    format!("{fd}.function.arguments 不是合法 JSON:{e}")
                                })?;
                            }
                        }
                        Some(Value::Object(_)) | Some(Value::Array(_)) => {}
                        _ => {
                            return Err(format!("{fd}.function.arguments 必须是 JSON 字符串或对象"))
                        }
                    }
                }
            }
        }
        // vLLM `SamplingParams._verify_args` 同口径：惩罚参数在受理前校验，
        // 非有限 / 越界一律 400，不许把 NaN/除零静默送进采样器。
        if let Some(v) = self.presence_penalty {
            if !v.is_finite() || !(-2.0..=2.0).contains(&v) {
                return Err(format!(
                    "presence_penalty 必须是 [-2, 2] 内的有限数(得 {v})"
                ));
            }
        }
        if let Some(v) = self.frequency_penalty {
            if !v.is_finite() || !(-2.0..=2.0).contains(&v) {
                return Err(format!(
                    "frequency_penalty 必须是 [-2, 2] 内的有限数(得 {v})"
                ));
            }
        }
        if let Some(v) = self.repetition_penalty {
            if !v.is_finite() || v <= 0.0 {
                return Err(format!(
                    "repetition_penalty 必须是大于 0 的有限数(得 {v})"
                ));
            }
        }
        // 未支持的关键参数:明确拒(而不是当没看见)
        if let Some(n) = self.extra.get("n") {
            if n.as_u64().unwrap_or(1) > 1 {
                return Err("n > 1 未支持(本服务单序列)".into());
            }
        }
        if self
            .extra
            .get("logprobs")
            .and_then(|v| v.as_bool())
            .unwrap_or(false)
        {
            return Err("logprobs 未支持".into());
        }
        if let Some(rf) = self.extra.get("response_format") {
            match rf.get("type").and_then(|t| t.as_str()) {
                None | Some("text") => {}
                Some(other) => return Err(format!("response_format={other:?} 未支持(仅 text)")),
            }
        }
        match self.tool_choice.as_ref() {
            None | Some(Value::Null) => {}
            Some(Value::String(s)) if s == "auto" => {}
            Some(other) => {
                return Err(format!("tool_choice={other} 未支持(仅 auto/缺省)"));
            }
        }
        Ok(())
    }

    /// 收下但**仍未生效**的参数 → 告警(不许静默)。
    /// AGT-06 后温度/停止串已真生效,此处只剩未知字段
    pub fn warnings(&self) -> Vec<String> {
        let mut out = Vec::new();
        if !self.extra.is_empty() {
            out.push(format!(
                "未知字段 {:?}",
                self.extra.keys().collect::<Vec<_>>()
            ));
        }
        out
    }

    /// **多段 content 文本尾部空白归一**(2026-12-01;服务端请求预处理)。
    ///
    /// 模板对每条消息的整个 content 做 `|trim`。如果服务端按“有图/无图”
    /// 决定补不补 `\n`，图片删除前后就会得到两套 token：带图时 `\n` 是
    /// 内部空白、保留；删图后它变成消息尾部、被模板剪掉。两轮在删点之前
    /// 就分叉。
    ///
    /// 这里不再猜客户端文案、也不再补分隔符：**统一吃掉每个 text part 的
    /// 尾部空白**。带图时该空白本来就是无意义的分隔；不带图时模板也会剪
    /// 掉它。归一后两种形态在渲染前是同一字符串。
    ///
    /// 影响面：
    /// - 只处理 **user 消息的数组 content**；plain string 不动（模板 trim 已覆盖）；
    /// - 正文逐字节保留，只动尾部 Unicode 空白；
    /// - image part / `owl_evict` / 顺序原样保留；
    /// - 幂等。
    pub fn normalize_multipart_text(&mut self) -> usize {
        let mut changed = 0usize;
        for m in &mut self.messages {
            if m.get("role").and_then(Value::as_str) != Some("user") {
                continue;
            }
            let Some(arr) = m.get_mut("content").and_then(Value::as_array_mut) else {
                continue;
            };
            for part in arr.iter_mut() {
                if !is_text_part(part) {
                    continue;
                }
                let Some(text) = part.get_mut("text") else {
                    continue;
                };
                let Some(s) = text.as_str() else {
                    continue;
                };
                let body = s.trim_end_matches(|c: char| c.is_whitespace());
                if body.len() == s.len() {
                    continue;
                }
                *text = Value::String(body.to_string());
                changed += 1;
            }
        }
        if changed > 0 {
            owl_shared::log_debug!(
                "chat",
                "多段 content 文本尾部空白归一:{changed} 处(删除吸收 / 前缀稳定)"
            );
        }
        changed
    }

    /// 采样覆写(AGT-06;`None`/空 = 请求未表达采样意图)
    pub fn sampler_override(&self) -> Option<TurnSampler> {
        let s = TurnSampler {
            temp: self.temperature.map(|v| v as f32),
            topk: self.top_k.map(|v| v as usize),
            topp: self.top_p.map(|v| v as f32),
            rep: self.repetition_penalty.map(|v| v as f32),
            frequency: self.frequency_penalty.map(|v| v as f32),
            presence: self.presence_penalty.map(|v| v as f32),
        };
        if s.is_empty() {
            None
        } else {
            Some(s)
        }
    }

    /// **按思考模式取采样覆写**：非思考模式且配置了
    /// `[sampling.non_thinking]` 时，以该预设为底，再叠加请求显式字段；
    /// 思考模式保持旧语义（请求未表达 = 继承引擎档位）。
    pub fn sampler_override_for(
        &self,
        thinking: bool,
        instruct: Option<&owl_shared::config::SamplingPreset>,
    ) -> Option<TurnSampler> {
        let req = self.sampler_override();
        let Some(p) = instruct.filter(|_| !thinking) else {
            return req;
        };
        let mut s = TurnSampler {
            temp: Some(p.temp),
            topk: Some(p.topk),
            topp: Some(p.topp),
            rep: Some(p.rep_penalty),
            frequency: Some(p.frequency_penalty),
            presence: Some(p.presence_penalty),
        };
        if let Some(r) = req {
            if let Some(v) = r.temp {
                s.temp = Some(v);
            }
            if let Some(v) = r.topk {
                s.topk = Some(v);
            }
            if let Some(v) = r.topp {
                s.topp = Some(v);
            }
            if let Some(v) = r.rep {
                s.rep = Some(v);
            }
            if let Some(v) = r.frequency {
                s.frequency = Some(v);
            }
            if let Some(v) = r.presence {
                s.presence = Some(v);
            }
        }
        Some(s)
    }

    /// **请求是否带图像块**(服务面早拒用;不改请求语义)。
    ///
    /// 只看 `content` 数组里的 `image` / `image_url` 形状,与 [`Self::images`]
    /// 的识别口径一致。纯文本档应在模板渲染/图像预处理之前用它拒,避免
    /// 先做无用的 base64 解码/expand 再让引擎报错。
    pub fn has_images(&self) -> bool {
        self.messages.iter().any(|m| {
            m.get("content")
                .and_then(Value::as_array)
                .is_some_and(|arr| arr.iter().any(is_image_part))
        })
    }

    /// **请求是否带视频块**（服务面早拒用）。
    pub fn has_videos(&self) -> bool {
        self.messages.iter().any(|m| {
            m.get("content")
                .and_then(Value::as_array)
                .is_some_and(|arr| arr.iter().any(is_video_part))
        })
    }

    /// **收集并预处理视频**（内容序 = 模板 `<|video_pad|>` 序；2026-12-15）。
    ///
    /// 抽帧/像素口径见 `roadmap.local/2026-12-15-视频输入面-施工单.md` §2：
    /// `fps` 缺省 2（块内可覆盖）、帧数夹 [4, max_frames] 后取偶、每帧
    /// `smart_resize` 到 32 对齐的 [131072, 262144] 像素区间（= 512² 档）。
    ///
    /// `evict` 恒 false：视频段的前缀无感删除还没做 ⇒ 客户端显式要删 = 400
    /// （不静默降级成"删不掉"）。
    pub fn videos(
        &self,
        args: &crate::domain::vision::VideoArgs,
    ) -> Result<Vec<owl_engine::TurnVideo>, String> {
        let mut out = Vec::new();
        for (i, m) in self.messages.iter().enumerate() {
            let Some(arr) = m.get("content").and_then(|c| c.as_array()) else {
                continue;
            };
            for (j, part) in arr.iter().enumerate() {
                if !is_video_part(part) {
                    continue;
                }
                let url = video_url_of(part)
                    .ok_or_else(|| format!("messages[{i}].content[{j}].video_url.url 缺失"))?;
                let fps = part.get("fps").and_then(Value::as_f64).map(|f| f as f32);
                let max_frames = part
                    .get("max_frames")
                    .and_then(Value::as_u64)
                    .map(|n| n as usize);
                if part.get("owl_evict").and_then(Value::as_bool) == Some(true) {
                    return Err(format!(
                        "messages[{i}].content[{j}]:视频段的前缀无感删除尚未支持(owl_evict 只对图像有效)"
                    ));
                }
                let video = crate::domain::vision::video_from_data_url(url, fps, max_frames, args)
                    .map_err(|e| format!("messages[{i}].content[{j}] 视频预处理失败: {e}"))?;
                out.push(owl_engine::TurnVideo {
                    video,
                    evict: false,
                });
            }
        }
        Ok(out)
    }

    /// **收集并预处理图像**(内容顺序 = 模板 `<|image_pad|>` 顺序)。
    ///
    /// 仅 data URL;`vision_processor` 只做 base64 解码 + 内容缓存（P5 起
    /// Qwen2VL 的 resize/patchify 在 `owl_models::vlm::preprocess`）。
    /// 无图像 = 空(纯文本逐字节旧行为)。
    ///
    /// **可删标记**(前缀无感删除;2026-10-23 用户裁决):图像 content part 上
    /// 的 `owl_evict: true` = 「这张图将来可能从历史里被删」。引擎**不自作
    /// 主张**:只有打了标 + `[vision] image_evict = true` 才补页对齐 pad 并
    /// 进删除候选;没打标 = 零行为差异。
    ///
    /// `auto_mark` = 服务端档位 `[vision] image_evict`：开启时**所有未显式
    /// 标记的图默认进入可删候选**。这是协议面的默认值，不透文本内容猜测
    /// 客户端语义；客户端若不想让某张图被删，显式发 `owl_evict: false`。
    pub fn images(
        &self,
        max_pixels: usize,
        auto_mark: bool,
    ) -> Result<Vec<owl_engine::TurnImage>, String> {
        let mut out = Vec::new();
        for (i, m) in self.messages.iter().enumerate() {
            let Some(arr) = m.get("content").and_then(|c| c.as_array()) else {
                continue;
            };
            for (j, part) in arr.iter().enumerate() {
                let is_image = part.get("type").and_then(|t| t.as_str()) == Some("image_url")
                    || part.get("image_url").is_some();
                if !is_image {
                    continue;
                }
                let url = part
                    .get("image_url")
                    .and_then(|v| v.get("url"))
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| {
                        format!("messages[{i}].content[{j}].image_url.url 缺失或非字符串")
                    })?;
                let image = crate::vision_processor::from_data_url(url, max_pixels)
                    .map_err(|e| format!("messages[{i}].content[{j}] 图像预处理失败: {e}"))?;
                let evict = match part.get("owl_evict") {
                    None | Some(Value::Null) => auto_mark,
                    Some(Value::Bool(b)) => *b,
                    Some(other) => {
                        return Err(format!(
                            "messages[{i}].content[{j}].owl_evict 必须是布尔值(得 {other})"
                        ))
                    }
                };
                out.push(owl_engine::TurnImage { image, evict });
            }
        }
        Ok(out)
    }

    /// 停止串归一(OpenAI 允许 string 或 string[];非法 = 结构化拒)
    pub fn stop_strings(&self) -> Result<Vec<String>, String> {
        let v = match &self.stop {
            None | Some(Value::Null) => return Ok(Vec::new()),
            Some(v) => v,
        };
        let list: Vec<String> = match v {
            Value::String(s) => vec![s.clone()],
            Value::Array(a) => a
                .iter()
                .map(|x| {
                    x.as_str()
                        .map(str::to_string)
                        .ok_or_else(|| "stop 数组元素必须是字符串".to_string())
                })
                .collect::<Result<_, _>>()?,
            _ => return Err("stop 必须是字符串或字符串数组".into()),
        };
        let list: Vec<String> = list.into_iter().filter(|s| !s.is_empty()).collect();
        if list.len() > MAX_STOP_SEQS {
            return Err(format!(
                "stop 串个数 {} 超过上限 {MAX_STOP_SEQS}",
                list.len()
            ));
        }
        if let Some(over) = list.iter().find(|s| s.len() > MAX_STOP_LEN) {
            return Err(format!("stop 串过长({}B > {MAX_STOP_LEN}B)", over.len()));
        }
        Ok(list)
    }

    /// **vLLM 同款归一**(`vllm/entrypoints/chat_utils.py::_postprocess_messages`):
    /// 模板期望 `assistant.tool_calls[].function.arguments` 是**对象**
    /// (Transformers 维护者约定:"need to be dicts not JSON str"),而 OpenAI
    /// 协议传的是 JSON 字符串 ⇒ 渲染前转 dict。附带:空 `tool_calls` 数组剔除
    /// **清掉历史 assistant reasoning 里残留的工具标记污染**。
    ///
    /// 此前流式解码把 `</parameter>` / `</function>` / 半截 `<parameter=...>`
    /// 漏进 reasoning_content；客户端把它存进历史后，`preserve_thinking=true`
    /// 会原样渲染回 prompt，模型看到自己的坏格式就会继续模仿 ⇒ 变成稳定复现。
    /// 这里在渲染前删掉含这些标记的 reasoning 字段（只动历史 assistant 的
    /// thinking，不改 content/tool_calls），切断自污染回路。
    pub fn strip_poisoned_reasoning(&mut self) -> usize {
        const MARKS: [&str; 6] = [
            "<tool_call>",
            "</tool_call>",
            "<function=",
            "</function>",
            "<parameter=",
            "</parameter>",
        ];
        fn has(v: &Value) -> bool {
            match v {
                Value::String(s) => MARKS.iter().any(|m| s.contains(m)),
                Value::Array(a) => a.iter().any(has),
                Value::Object(o) => o.values().any(has),
                _ => false,
            }
        }
        let mut n = 0usize;
        for m in self.messages.iter_mut() {
            if m.get("role").and_then(|r| r.as_str()) != Some("assistant") {
                continue;
            }
            let Some(o) = m.as_object_mut() else { continue };
            let poisoned = ["reasoning_content", "reasoning"]
                .iter()
                .any(|k| o.get(*k).is_some_and(has));
            if poisoned {
                o.remove("reasoning_content");
                o.remove("reasoning");
                n += 1;
            }
        }
        n
    }

    /// (回到普通 assistant 路径,保持模板分支一致)。
    ///
    /// 实证:本机 0.8B 原版模板遇字符串参数直接抛
    /// `Can only get item pairs from a mapping`(**HF 里同样失败**)⇒ 不归一是
    /// 结构性不可用,不是风格问题。
    pub fn normalize_tool_calls(&mut self) -> Result<(), String> {
        for (i, m) in self.messages.iter_mut().enumerate() {
            if m.get("role").and_then(|r| r.as_str()) != Some("assistant") {
                continue;
            }
            let empty = m
                .get("tool_calls")
                .and_then(|t| t.as_array())
                .map(|a| a.is_empty())
                == Some(true);
            if empty {
                if let Some(o) = m.as_object_mut() {
                    o.remove("tool_calls");
                }
                continue;
            }
            let Some(arr) = m.get_mut("tool_calls").and_then(|t| t.as_array_mut()) else {
                continue;
            };
            for (j, tc) in arr.iter_mut().enumerate() {
                let fd = format!("messages[{i}].tool_calls[{j}]");
                let ty = tc
                    .get("type")
                    .and_then(|v| v.as_str())
                    .unwrap_or("function");
                if ty != "function" {
                    return Err(format!("{fd}.type={ty:?} 未支持(仅 function)"));
                }
                let f = tc
                    .get_mut("function")
                    .and_then(|f| f.as_object_mut())
                    .ok_or_else(|| format!("{fd}.function 缺失或非对象"))?;
                let args = f
                    .get_mut("arguments")
                    .ok_or_else(|| format!("{fd}.function.arguments 缺失"))?;
                let norm = match &*args {
                    Value::String(s) if s.trim().is_empty() => Value::Object(Map::new()),
                    Value::String(s) => serde_json::from_str(s)
                        .map_err(|e| format!("{fd}.function.arguments 不是合法 JSON:{e}"))?,
                    v @ (Value::Object(_) | Value::Array(_)) => v.clone(),
                    other => {
                        return Err(format!("{fd}.function.arguments 类型非法:{other}"));
                    }
                };
                *args = norm;
            }
        }
        Ok(())
    }

    /// 生成步数(夹紧到 `agent.max_generation_length`;夹紧情况返回 true 供调用方告警)
    pub fn max_new(&self, agent: &AgentCfg) -> (usize, bool) {
        let want = self
            .max_tokens
            .filter(|v| *v > 0)
            .unwrap_or(agent.max_generation_length);
        (
            want.min(agent.max_generation_length),
            want > agent.max_generation_length,
        )
    }

    /// **模板 kwargs 的唯一组装点**(vLLM `build_chat_params` 同款)。
    ///
    /// OpenAI 面的 `reasoning_effort` 与 Qwen 模板面的 `enable_thinking`
    /// 是同一个状态的两个入口；Qwen4 原生控制还接受 `chat_template_kwargs.thinking`
    /// 别名（vLLM `Qwen4Parser` 语义：`thinking` 覆盖 `enable_thinking`）。
    /// `reasoning_effort=none` 按 vLLM renderer 归一成 `off`（Qwen4 compat
    /// 模板只认 `xhigh/high/low/off`）。
    /// `defaults` = `chat_template.toml` 里的变量；请求 kwargs 覆盖它。
    pub fn effective_template_kwargs(&self, defaults: &Map<String, Value>) -> Map<String, Value> {
        let mut kw = defaults.clone();
        normalize_thinking_kwargs(&mut kw);
        let req_toggle_present = self.chat_template_kwargs.as_ref().is_some_and(|k| {
            k.contains_key("thinking") || k.contains_key("enable_thinking")
        });
        if let Some(req) = &self.chat_template_kwargs {
            let mut req_kw = req.clone();
            normalize_thinking_kwargs(&mut req_kw);
            for (k, v) in req_kw {
                kw.insert(k, v);
            }
        }
        // 顶层 `think` 是 `enable_thinking` 的**别名**（比档位派生更直接，但不如
        // `chat_template_kwargs.enable_thinking/thinking` 明确）。
        if let Some(t) = self.think {
            if !req_toggle_present {
                kw.insert("enable_thinking".into(), json!(t));
            }
        }
        if let Some(e) = &self.reasoning_effort {
            let eff = if reasoning_off(e) { "off" } else { e.as_str() };
            kw.insert("reasoning_effort".into(), json!(eff));
            // 请求显式 `enable_thinking` / `thinking` / 顶层 `think` 优先；否则由
            // 请求档位派生（覆盖文件里的缺省 —— 请求 > 文件 > 模板自带）。
            if !req_toggle_present && self.think.is_none() {
                kw.insert("enable_thinking".into(), json!(!reasoning_off(e)));
            }
        }
        kw
    }

    /// 开启思考?(模板契约:未给 = 模板缺省 true)
    ///
    /// 与 [`effective_template_kwargs`](Self::effective_template_kwargs)
    /// 同口径：显式 `enable_thinking` > `reasoning_effort` none/off > true。
    /// 不能让模板关思考而 splitter 仍按 think 态启动。
    pub fn enable_thinking(&self, defaults: &Map<String, Value>, has_tools: bool) -> bool {
        let kw = self.effective_template_kwargs(defaults);
        if let Some(v) = kw.get("enable_thinking").and_then(Value::as_bool) {
            return v;
        }
        if let Some(e) = kw.get("reasoning_effort").and_then(Value::as_str) {
            if reasoning_off(e) {
                return false;
            }
        }
        // **模板对称律**：Qwen 模板里 `auto_disable_thinking_with_tools and
        // _has_tools` 会关思考 ⇒ splitter 必须同相启动，否则正文全被吞进
        // `reasoning_content`。变量现在住 `chat_template.toml`。
        if has_tools
            && kw
                .get("auto_disable_thinking_with_tools")
                .and_then(Value::as_bool)
                == Some(true)
        {
            return false;
        }
        true
    }
}

/// **SSE 静默保活间隔（毫秒；传输层策略，不是引擎配置）**。
///
/// 长 prefill（100k prompt 是分钟级）期间流上一个字节都不写 ⇒ chunked 写永远
/// 不会失败 ⇒ 对端 FIN 无人察觉 ⇒ 引擎把整段 prefill 白跑完。这里按周期写一帧
/// SSE **注释**（`: keepalive`；解析器按规范忽略），写失败 = 连接已死 ⇒ 立刻弃流。
///
/// 2026-11-16：`[runtime] keepalive_ms` 键已删 —— 这是传输层决定，操作员没有
/// 信息量去改它。
pub(crate) const SSE_KEEPALIVE_MS: u64 = 1000;

/// `reasoning_effort` 的关思考词（与快照模板同口径；大小写不敏感）。
fn reasoning_off(e: &str) -> bool {
    e.eq_ignore_ascii_case("none") || e.eq_ignore_ascii_case("off")
}

/// 模板 kwargs 归一化（vLLM Qwen4 控制语义）：
/// - `thinking` 是 `enable_thinking` 的原生别名，且 `thinking` 优先；
/// - `reasoning_effort=none` → `off`（Qwen4 compat 模板值域只有 xhigh/high/low/off）。
fn normalize_thinking_kwargs(kw: &mut Map<String, Value>) {
    if let Some(t) = kw.remove("thinking") {
        kw.insert("enable_thinking".into(), t);
    }
    let effort = kw
        .get("reasoning_effort")
        .and_then(Value::as_str)
        .map(str::to_owned);
    if let Some(e) = effort {
        if e.eq_ignore_ascii_case("none") {
            kw.insert("reasoning_effort".into(), json!("off"));
        }
    }
}

// ============================================================================
// §2 JSON 构造
// ============================================================================

// 结构性豁免(2026-11-02 clippy 清理):派发/契约 ABI:参数表就是调用面,拆结构体会把每个调用点变成二次装箱
#[allow(clippy::too_many_arguments)]
pub fn completion_json(
    id: &str,
    model: &str,
    msg: &Value,
    finish_reason: &str,
    prompt_tokens: usize,
    completion_tokens: usize,
    cached_tokens: usize,
    reasoning_tokens: usize,
) -> Value {
    json!({
        "id": id,
        "object": "chat.completion",
        "created": now(),
        "model": model,
        "choices": [{
            "index": 0,
            "message": msg,
            "finish_reason": finish_reason,
        }],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
            "prompt_tokens_details": {"cached_tokens": cached_tokens},
            "completion_tokens_details": {"reasoning_tokens": reasoning_tokens},
        },
    })
}

/// 流式 chunk(delta 由调用方拼;首 chunk 传 role,末 chunk 传 finish_reason)
pub fn chunk_json(id: &str, model: &str, delta: Value, finish_reason: Option<&str>) -> Value {
    json!({
        "id": id,
        "object": "chat.completion.chunk",
        "created": now(),
        "model": model,
        "choices": [{
            "index": 0,
            "delta": delta,
            "finish_reason": finish_reason,
        }],
    })
}

pub fn error_json(msg: impl Into<String>) -> Value {
    json!({"error": {"message": msg.into(), "type": "invalid_request_error"}})
}

/// **契约溢出类**拒绝的规范短语(pi 的 `OVERFLOW_PATTERNS` 原文之一)。
///
/// 用途:引擎的预算越界拒绝(`submit: prompt N + 生成 M 超预算 K`)是**中文裸
/// 报文**——pi 的 `isContextOverflow()` **只看报文文本**与它的
/// `OVERFLOW_PATTERNS` 做正则匹配(bundle 实测:`prompt (is )?too long` /
/// `prompt exceeds max length` / `/request_too_large/` /
/// `input is too long for requested model` / `exceeds the context window` /
/// `exceeds … maximum context length…`);不在词表里 ⇒ pi 当**普通 400**
/// 原样展示,**不触发自动 compaction** —— 这正是《设计》§3.6
/// 「上下文超限须归一化为 context_length_exceeded 语义」的挂账项。
///
/// 修法:越界拒绝一律在 message 尾追加本短语 + `code` 字段;两轮重试
/// (pi 压缩后重发)即自愈。
pub(crate) const OVERFLOW_PHRASE: &str = "prompt exceeds max length";

/// 引擎"预算越界"的稳定标记(中文诊断是引擎的既有输出)
fn is_budget_reject(err: &str) -> bool {
    err.contains("超预算")
}

/// 拒绝面 → wire 归一化(唯一实现;两处拒绝出口共用)
pub fn error_json_for_reject(err: String) -> Value {
    if is_budget_reject(&err) {
        return json!({"error": {
            "message": format!(
                "{err}({OVERFLOW_PHRASE}: prompt + max_tokens > max_context_length;请缩短上下文/压缩历史后重试)"
            ),
            "type": "invalid_request_error",
            "code": "context_length_exceeded",
        }});
    }
    error_json(err)
}

fn now() -> u64 {
    unix().as_secs()
}

pub(crate) fn unix() -> std::time::Duration {
    std::time::SystemTime::now()
        // 系统时钟回拨兜底 → 0(非失败路径;仅用于时间戳/ID)
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
}

pub fn completion_id() -> String {
    format!("chatcmpl-{:x}", unix().as_nanos())
}

/// 日志用长文截断
pub(crate) fn preview(s: &str) -> String {
    const N: usize = 60;
    if s.chars().count() <= N {
        s.to_string()
    } else {
        format!("{}…", s.chars().take(N).collect::<String>())
    }
}

// ============================================================================
// §3 chat completions 事件流消费(三通道)
// ============================================================================

/// 引擎事件回流通道深度(与提交通道同档;R2 命名)
pub(crate) const SINK_CAPACITY: usize = 64;

/// **取消回执的等待上限**。
///
/// 2026-11-16 P4 后它**不再是正确性依赖**（会话串行在引擎队列里，同会话后继
/// turn 自己会等前一个终了）。仍等回执是为了让取消尽快落地、别把队列位占着。
/// 引擎在**步边界**处理取消，实测通常 <1.2s；5s 是「引擎已经不正常」的兜底，
/// 超时只告警（不静默）并继续收尾。
pub(crate) const ABORT_ACK_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(5);

/// 应答出口策略(流式 = 逐帧发射;非流式 = 聚合整包)
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum ReplyMode {
    Stream,
    Aggregate,
}

/// usage 账本(单源:prompt 初值 = Accepted 捎带,Prefill 末笔覆盖;
/// completion = Token 事件计数,1 事件 = 1 采样步 = 1 token;
/// cached = Accepted 捎带的**前缀命中量**,AGT-12)
#[derive(Default)]
pub(crate) struct Usage {
    pub(crate) prompt: usize,
    pub(crate) completion: usize,
    /// 思考相位采样步数(`completion_tokens_details.reasoning_tokens`;
    /// 真源 = [`ChannelSplitter::reasoning_steps`],在 Completed 时取终值)
    pub(crate) reasoning: usize,
    pub(crate) cached: usize,
}

/// 非流式聚合器(三通道 → 单条 message)
#[derive(Default)]
pub(crate) struct Agg {
    pub(crate) text: String,
    pub(crate) reason: String,
    pub(crate) tools: Vec<(String, String, String)>, // (id, name, arguments)
    pub(crate) seed: u64,
    /// 本轮是否已向 Text 通道产出过非空正文（流式模式也记账；自动重试判据）
    pub(crate) saw_text: bool,
}

impl Agg {
    /// 工具调用 id(进程内唯一;pi 按 index 归并,id 只作标识)
    pub(crate) fn tool_id(&self, index: usize) -> String {
        format!("call_{:x}_{index}", self.seed)
    }
}

/// 把模板里的每个 `<|image_pad|>` 展开成 `grid_h*grid_w/4` 个。
///
/// 顺序 = `images` 序(内容序)。少/多占位 = 400(不许静默错位)。
pub(crate) fn expand_image_pads(
    prompt: &str,
    images: &[owl_engine::TurnImage],
) -> Result<String, String> {
    const PAD: &str = "<|image_pad|>";
    let mut out = String::with_capacity(prompt.len());
    let mut rest = prompt;
    for (i, img) in images.iter().enumerate() {
        let pos = rest
            .find(PAD)
            .ok_or_else(|| format!("模板缺第 {i} 张图的 <|image_pad|> 占位"))?;
        out.push_str(&rest[..pos]);
        let n = (img.image.grid.1 * img.image.grid.2) / 4;
        for _ in 0..n {
            out.push_str(PAD);
        }
        rest = &rest[pos + PAD.len()..];
    }
    if rest.contains(PAD) {
        return Err(format!("模板的 <|image_pad|> 多于图像数 {}", images.len()));
    }
    out.push_str(rest);
    Ok(out)
}

/// 把模板里的每个 `<|video_pad|>` 展开成 `grid_t*(h/2)*(w/2)` 个
/// （= 视频的**合并后** token 数，与 `rope_index` 的网格展开逐数对齐）。
///
/// 顺序 = `videos` 序（内容序）。少/多占位 = 400（不许静默错位）。
pub(crate) fn expand_video_pads(
    prompt: &str,
    videos: &[owl_engine::TurnVideo],
) -> Result<String, String> {
    const PAD: &str = "<|video_pad|>";
    let mut out = String::with_capacity(prompt.len());
    let mut rest = prompt;
    for (i, v) in videos.iter().enumerate() {
        let pos = rest
            .find(PAD)
            .ok_or_else(|| format!("模板缺第 {i} 段视频的 <|video_pad|> 占位"))?;
        out.push_str(&rest[..pos]);
        let (gt, gh, gw) = v.video.grid;
        let n = gt * (gh / 2) * (gw / 2);
        if n == 0 {
            return Err(format!("第 {i} 段视频的网格非法: {:?}", v.video.grid));
        }
        for _ in 0..n {
            out.push_str(PAD);
        }
        rest = &rest[pos + PAD.len()..];
    }
    if rest.contains(PAD) {
        return Err(format!("模板的 <|video_pad|> 多于视频数 {}", videos.len()));
    }
    out.push_str(rest);
    Ok(out)
}

/// **原始请求 JSON 落盘**(显式诊断开关；每请求一份，便于前端联调复现)。
///
/// 文件名用纳秒 + pid + attempt；`create_new` 防并发覆盖。落盘失败只 WARN，
/// 不影响请求本身（诊断面不能把主路径打死）。
pub(crate) fn dump_request(dir: &std::path::Path, body: &[u8]) {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let pid = std::process::id();
    for attempt in 0..100u32 {
        let path = dir.join(format!("req-{nanos}-{pid}-{attempt}.json"));
        match std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)
        {
            Ok(mut f) => {
                if let Err(e) = f.write_all(body) {
                    owl_shared::log_warn!("request-dump", "写入失败 {}: {e}", path.display());
                } else {
                    owl_shared::log_debug!(
                        "request-dump",
                        "落盘 {} ({}B)",
                        path.display(),
                        body.len()
                    );
                }
                return;
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => {
                owl_shared::log_warn!("request-dump", "创建失败 {}: {e}", path.display());
                return;
            }
        }
    }
    owl_shared::log_warn!("request-dump", "同一纳秒 100 次文件名冲突，放弃落盘");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn has_images_detects_image_blocks_only() {
        let text = serde_json::from_value::<ChatRequest>(json!({
            "messages": [{"role": "user", "content": "hello"}]
        }))
        .expect("text request");
        assert!(!text.has_images());

        let image_url = serde_json::from_value::<ChatRequest>(json!({
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": "look"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}
            ]}]
        }))
        .expect("image_url request");
        assert!(image_url.has_images());

        let image_type = serde_json::from_value::<ChatRequest>(json!({
            "messages": [{"role": "user", "content": [
                {"type": "image", "image_url": "data:image/png;base64,AA=="}
            ]}]
        }))
        .expect("image type request");
        assert!(image_type.has_images());
    }

    #[test]
    fn penalty_bounds_match_vllm() {
        for (i, (body, ok)) in [
            (json!({"messages":[{"role":"user","content":"hi"}], "presence_penalty": 2.0}), true),
            (json!({"messages":[{"role":"user","content":"hi"}], "presence_penalty": 2.01}), false),
            (json!({"messages":[{"role":"user","content":"hi"}], "frequency_penalty": -2.0}), true),
            (json!({"messages":[{"role":"user","content":"hi"}], "frequency_penalty": -2.01}), false),
            (json!({"messages":[{"role":"user","content":"hi"}], "repetition_penalty": 0.5}), true),
            (json!({"messages":[{"role":"user","content":"hi"}], "repetition_penalty": 0.0}), false),
        ]
        .into_iter()
        .enumerate()
        {
            let r: ChatRequest = serde_json::from_value(body).expect("parse");
            assert_eq!(r.validate().is_ok(), ok, "penalty bounds case {i}");
        }
    }
}
