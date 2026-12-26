//! Tokenizer(通用能力;`tokenizers` crate 直载 tokenizer.json)。
//!
//! **拆分律适用(§四 23)**:本模块只含**全模型共用机制**——编解码、
//! eos 判定、chat 包装的执行形态;**家族特有事实**(eos 特殊 token 名、
//! chat 格式串)由各 specs/<family>.rs 以参数注入(见
//! `formats::qwen35::load_tokenizer`)。tokenizer.json 本身是每份模型快照
//! 自带资产,与权重同目录加载。
//!
//! 挂账:serving 层读快照内 chat_template.jinja + `hf-chat-template` 渲染,
//! 才是模板真通用;ChatFormat 前后缀对是纯文本单轮路径的通用表达。

use crate::contract::ModelError;
use std::path::Path;
use std::sync::Mutex;

/// chat 文本路径格式(前后缀对 + 多轮模板;数据而非代码 —— 任何家族可表达)。
/// jinja 视觉宏归 serving 层;多轮渲染经 [`ChatFormat::render_chat`]。
#[derive(Clone, Debug)]
pub struct ChatFormat {
    /// 用户内容前缀(如 Qwen:`<|im_start|>user\n`)
    pub prefix: String,
    /// 用户内容后缀 + 助手起手(如 Qwen:`<|im_end|>\n<|im_start|>assistant\n`)
    pub suffix: String,
    /// 多轮:消息开启(如 Qwen:`<|im_start|>`;role + 换行由渲染拼接)
    pub im_open: String,
    /// 多轮:消息收尾(如 Qwen:`<|im_end|>\n`)
    pub im_close: String,
    /// 多轮:assistant 起手(如 Qwen:`<|im_start|>assistant\n`)
    pub assistant_open: String,
    /// 非思考模式的空 think 预填(如 Qwen:`<think>\n\n</think>\n\n`;
    /// §三十二/三十三:格式约束任务缺它 = N/A/答案段损坏;"" = 思考模式)
    pub think_prefill: String,
}

impl ChatFormat {
    /// 多轮渲染:(role, text) 序列 → 家族模板;thinking = false 时尾填
    /// 空 think 块(Qwen3 非思考模式;缺它格式约束任务答 N/A/空)。
    pub fn render_chat(&self, msgs: &[(&str, &str)], thinking: bool) -> String {
        let mut out = String::new();
        for (role, text) in msgs {
            out += &format!("{}{}\n{text}{}\n", self.im_open, role, self.im_close);
        }
        out += &self.assistant_open;
        if !thinking {
            out += &self.think_prefill;
        }
        out
    }
}

/// 分词器声明(家族特有事实的**数据形态**;住 `ModelSpec.tokenizer`,
/// 与 dims/层型表同族 —— 模型档位用什么分词器,是声明不是函数)
#[derive(Clone, Debug)]
pub struct TokenizerSpec {
    /// 终止 token 名族(加载期经词表解析为 id;如 Qwen: im_end/endoftext)
    pub eos_tokens: Vec<&'static str>,
    /// chat 文本路径格式(单轮;多轮/jinja 挂账 serving)
    pub chat: ChatFormat,
}

/// **chat 协议**（分段编码；`Some` = 本档按官方协议组装 prompt）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Protocol {
    Qwen4,
}

/// Tokenizer(编解码 + eos 判定 + chat 包装;家族事实经声明注入)
pub struct Tokenizer {
    inner: tokenizers::Tokenizer,
    /// **数据段编码器**（2026-12-06，Qwen4 协议）：与 `inner` 同一份 BPE，但
    /// **不装 added tokens** ⇒ `<|im_start|>` / `<think>` 这类协议串按普通
    /// 字节流编码，不会被识别成控制 token。
    ///
    /// `None` = 源不是 `tokenizer.json`（GGUF 内嵌词表）⇒ 数据段编码**响亮拒**
    /// （不静默退化：识别 special 的数据段会让用户内容变成控制序列）。
    data: Option<tokenizers::Tokenizer>,
    /// **chat 协议**（None = 旧的面 ChatFormat 路径；`Some` = 分段协议）
    protocol: Option<Protocol>,
    /// 终止 token 族(由注入的特殊 token 名解析;生成循环遇任一即停)
    eos_ids: Vec<u32>,
    /// tokenizer 声明为 special 的 added token id 集（用于流式 parser 区分
    /// 真控制符与普通文本里拼出的同名标记）
    special_ids: std::collections::HashSet<u32>,
    fmt: ChatFormat,
    /// **上一份 prompt 的编码缓存**（2026-11-26）：GUI agent 每轮重发全量
    /// 历史，73k prompt 全量 encode 约 80ms。只在**同一 tokenizer 实例**内
    /// 复用，单条目即可（agent 单会话）；更换会话时公共前缀不足会自然回退。
    prefix_cache: Mutex<Option<PrefixCache>>,
}

/// 上一份 prompt 的 token 序列 + 字节 offset（用于找安全切点）。
struct PrefixCache {
    text: String,
    ids: Vec<u32>,
    offsets: Vec<(usize, usize)>,
}

impl Tokenizer {
    /// **内嵌词表路径**(GGUF 单文件自给;设计 REQ-GGUF-02):词表已由
    /// `formats::gguf::build_vocab` 从 `tokenizer.ggml.*` 造成,此处只接件。
    ///
    /// 与 [`from_spec`](Self::from_spec) 的差别**只在 eos 来源**:HF 盘上给的是
    /// **名**(`eos_tokens` ⇒ 查表得 id),GGUF 盘上直接给 **id**
    /// (`tokenizer.ggml.eos_token_id`)—— 同一条事实的两个来源,不重复解析。
    pub fn from_parts(inner: tokenizers::Tokenizer, eos_ids: Vec<u32>, fmt: ChatFormat) -> Self {
        let special_ids = added_special_ids(&inner);
        Self {
            inner,
            data: None,
            protocol: None,
            eos_ids,
            special_ids,
            fmt,
            prefix_cache: Mutex::new(None),
        }
    }

    /// 从模型快照目录加载(tokenizer.json 必在)+ 按 spec 注入家族事实
    pub fn from_spec(dir: &Path, spec: &TokenizerSpec) -> Result<Self, ModelError> {
        let p = dir.join("tokenizer.json");
        let inner = tokenizers::Tokenizer::from_file(&p)
            .map_err(|e| ModelError::Msg(format!("tokenizer 加载 {p:?}: {e}")))?;
        let eos_ids = spec
            .eos_tokens
            .iter()
            .filter_map(|t| inner.token_to_id(t))
            .collect();
        let data = build_data_encoder(&p);
        let data = match data {
            Ok(d) => Some(d),
            Err(e) => {
                owl_shared::log_warn!(
                    "tok",
                    "{e}；数据段编码（allow_special=false）将响亮拒（协议档需要 tokenizer.json）"
                );
                None
            }
        };
        let special_ids = added_special_ids(&inner);
        Ok(Self {
            inner,
            data,
            protocol: None,
            eos_ids,
            special_ids,
            fmt: spec.chat.clone(),
            prefix_cache: Mutex::new(None),
        })
    }

    /// 文本 → token id(不自动加特殊 token;调用方经 chat_wrap 拼模板)
    pub fn encode(&self, text: &str) -> Vec<u32> {
        match self.try_encode(text) {
            Ok(ids) => ids,
            Err(e) => {
                // 不静默(2026-10-17 审查 §六轮):编码失败 = 空 token 序列会让上层
                // 以为"这段文本是空的" ⇒ 必须留下痕迹。**新调用方用 [`try_encode`]**
                // (显式 Result);这里保留旧行为是为了不动线上 16 处调用(另案)。
                owl_shared::log_warn!("tok", "{e};回退空序列");
                Vec::new()
            }
        }
    }

    /// **显式 Result 版编码**(G5③:服务面 `/tokenize`)—— 不走 [`encode`]
    /// 的吞错回退:"编码失败"与"文本是空的"必须可分。
    pub fn try_encode(&self, text: &str) -> Result<Vec<u32>, String> {
        self.try_encode_offsets(text).map(|(ids, _)| ids)
    }

    /// **挂协议**（loader 知道家族；tokenizer 自己不猜）。
    pub fn with_protocol(mut self, p: Protocol) -> Self {
        self.protocol = Some(p);
        self
    }

    pub fn protocol(&self) -> Option<Protocol> {
        self.protocol
    }

    /// **结构化单轮 chat 编码**（协议档唯一入口）。
    ///
    /// 与 `chat_wrap + try_encode` 的差别：这里**逐段**编码（脚手架段识别控制
    /// 符、用户数据段绝不），用户内容里的控制串不会被当成协议。
    pub fn try_encode_chat(
        &self,
        user: &str,
        opts: &crate::protocol::ChatOpts,
    ) -> Result<Vec<u32>, String> {
        match self.protocol {
            Some(Protocol::Qwen4) => {
                let msgs = [crate::protocol::Msg {
                    role: crate::protocol::Role::User,
                    content: user,
                    reasoning: None,
                }];
                let segs = crate::protocol::qwen4::render_segments(&msgs, opts);
                crate::protocol::qwen4::encode_segments(self, &segs)
            }
            None => Err("本 tokenizer 未挂 chat 协议（请走 chat_wrap + try_encode）".into()),
        }
    }

    /// **分段编码**（Qwen4 协议，2026-12-06）。
    ///
    /// - `allow_special = true`：协议脚手架段（`<|im_start|>` / `<think>` …）
    ///   按 added token 识别，得到官方控制 token id；
    /// - `allow_special = false`：数据段（用户/工具内容）**绝不**识别控制符，
    ///   按普通文本走 BPE —— 这是官方 `tokenize_segment(allow_special=False)`
    ///   的逐字语义（README-tokenizer 的 `sanitize_control_tokens` 差异点）。
    pub fn try_encode_segment(&self, text: &str, allow_special: bool) -> Result<Vec<u32>, String> {
        if allow_special {
            return Ok(self
                .inner
                .encode(text, false)
                .map_err(|e| format!("tokenize 失败: {e}"))?
                .get_ids()
                .to_vec());
        }
        let Some(data) = self.data.as_ref() else {
            return Err(
                "数据段编码不可用：本 tokenizer 源没有 tokenizer.json（GGUF 内嵌词表）—— \
                 协议档不能把数据段按 special 编码"
                    .into(),
            );
        };
        Ok(data
            .encode(text, false)
            .map_err(|e| format!("tokenize(数据段) 失败: {e}"))?
            .get_ids()
            .to_vec())
    }

    /// 编码 + 逐 token 字节 offset（前缀复用找安全切点用）。
    // 结构性豁免：返回值就是“ids + 每个 token 的字节 offset”两列契约。
    #[allow(clippy::type_complexity)]
    fn try_encode_offsets(&self, text: &str) -> Result<(Vec<u32>, Vec<(usize, usize)>), String> {
        let enc = self
            .inner
            .encode(text, false)
            .map_err(|e| format!("tokenize 失败: {e}"))?;
        Ok((enc.get_ids().to_vec(), enc.get_offsets().to_vec()))
    }

    /// **prompt 前缀复用编码**（2026-11-26）。
    ///
    /// 与上一份 prompt 的公共前缀足够长时，只 encode 新增后缀：
    /// - 切点只落在**换行/空白**（且对齐上一份 token offset），避免 BPE
    ///   跨切点合并；
    /// - 复用前缀 token + suffix token，offset 平移；
    /// - `verify` 时额外全量 encode 对拍（debug 档），不一致则回退全量并
    ///   留下 ERROR —— 正确性优先，生产不付这份钱。
    pub fn try_encode_prefix_cached(&self, text: &str, verify: bool) -> Result<Vec<u32>, String> {
        let prev = self.prefix_cache.lock().ok().and_then(|mut g| g.take());
        let Some(prev) = prev else {
            let (ids, offsets) = self.try_encode_offsets(text)?;
            self.store_prefix(text, &ids, &offsets);
            return Ok(ids);
        };
        let Some((cut, prefix_n)) = pick_prefix_cut(&prev.text, &prev.offsets, text) else {
            let (ids, offsets) = self.try_encode_offsets(text)?;
            self.store_prefix(text, &ids, &offsets);
            return Ok(ids);
        };
        let (suffix_ids, suffix_offsets) = self.try_encode_offsets(&text[cut..])?;
        let mut ids = prev.ids[..prefix_n].to_vec();
        ids.extend_from_slice(&suffix_ids);
        let mut offsets = prev.offsets[..prefix_n].to_vec();
        offsets.extend(suffix_offsets.iter().map(|(lo, hi)| (lo + cut, hi + cut)));
        if verify {
            let (full_ids, full_offsets) = self.try_encode_offsets(text)?;
            if full_ids != ids {
                owl_shared::log_error!(
                    "tok",
                    "前缀复用对拍失败:prefix={} suffix={} 复用={} 全量={} ⇒ 回退全量",
                    prefix_n,
                    suffix_ids.len(),
                    ids.len(),
                    full_ids.len()
                );
                self.store_prefix(text, &full_ids, &full_offsets);
                return Ok(full_ids);
            }
        }
        self.store_prefix(text, &ids, &offsets);
        Ok(ids)
    }

    fn store_prefix(&self, text: &str, ids: &[u32], offsets: &[(usize, usize)]) {
        if let Ok(mut g) = self.prefix_cache.lock() {
            *g = Some(PrefixCache {
                text: text.to_string(),
                ids: ids.to_vec(),
                offsets: offsets.to_vec(),
            });
        }
    }

    /// token id → 文本(skip special;增量解码 = 全量解码后取后缀差分,
    /// byte-level BPE 的多字节字符跨 token 场景由全量重解天然兜住)
    pub fn decode(&self, ids: &[u32]) -> String {
        self.inner.decode(ids, true).unwrap_or_else(|e| {
            // 同上:失败 = 空串(上层会当成"没有输出")⇒ 留下痕迹
            owl_shared::log_warn!("tok", "decode 失败({e});回退空串");
            String::new()
        })
    }

    /// **生成流/终态解码（保留协议特殊 token）**。
    /// `` / `<tool_call>` / `</tool_call>` 是
    /// tokenizer 的 `special=true` added token；`decode(ids, true)` 会把它们
    /// 整段吞掉 ⇒ 服务端三通道解析器看不到 `</think>`（正文全落进
    /// reasoning_content、content 为空）、也看不到 `<tool_call>` 壳。
    /// 这条必须走 `skip_special_tokens=false`，协议标记原样交给上层解析。
    pub fn decode_keep_special(&self, ids: &[u32]) -> String {
        self.inner.decode(ids, false).unwrap_or_else(|e| {
            owl_shared::log_warn!("tok", "decode(keep special) 失败({e});回退空串");
            String::new()
        })
    }

    /// **prompt 是否已是完整 chat 模板文本**（服务层先渲染模板、再交引擎）。
    ///
    /// 判据用本模型 `ChatFormat` 的 `im_open`，与家族声明同源；
    /// 不按 Qwen 专用标记硬编码（非 Qwen 模板会被二次 `chat_wrap`）。
    pub fn is_chat_rendered(&self, text: &str) -> bool {
        text.contains(&self.fmt.im_open) || text.contains(&self.fmt.assistant_open)
    }

    /// 该 token id 是否 tokenizer 声明的 special/added 控制 token。
    pub fn is_special_token(&self, id: u32) -> bool {
        self.special_ids.contains(&id)
    }

    /// 终止 token 判定(生成循环停机条件)
    pub fn is_eos(&self, id: u32) -> bool {
        self.eos_ids.contains(&id)
    }

    /// 已解析的终止 id 族(GenSpec.eos_ids 的原料)
    pub fn eos_ids(&self) -> &[u32] {
        &self.eos_ids
    }

    /// 纯文本单轮 chat 包装(执行形态通用;格式串是注入的家族事实)
    pub fn chat_wrap(&self, user_content: &str) -> String {
        format!("{}{user_content}{}", self.fmt.prefix, self.fmt.suffix)
    }

    /// **多轮渲染面**(家族模板;`ChatFormat::render_chat` 的只读入口)。
    ///
    /// 用途:agent 多轮 / 门控里"P 必须逐轮增长"的场景(需要拼 prior turns);
    /// 单轮仍走 [`Self::chat_wrap`]。
    pub fn chat_format(&self) -> &ChatFormat {
        &self.fmt
    }
}

/// 从上一份 `(text, offsets)` 与新 `text` 找一个安全复用切点。
///
/// 返回 `(cut_bytes, prefix_token_n)`；切点优先落在换行后，其次空白前，
/// 且退到上一份 token 边界。`None` = 公共前缀太短/找不到安全点。
fn pick_prefix_cut(
    prev_text: &str,
    prev_offsets: &[(usize, usize)],
    text: &str,
) -> Option<(usize, usize)> {
    const MIN_COMMON: usize = 4096;
    let common = prev_text
        .as_bytes()
        .iter()
        .zip(text.as_bytes())
        .take_while(|(a, b)| a == b)
        .count();
    if common < MIN_COMMON {
        return None;
    }
    let mut c = common.min(text.len());
    while c > 0 && !text.is_char_boundary(c) {
        c -= 1;
    }
    // 优先换行后（消息边界），否则退到空白字符起点。
    let cut = text[..c]
        .rfind('\n')
        .map(|i| i + 1)
        .or_else(|| text[..c].rfind(char::is_whitespace))
        .unwrap_or(0);
    if cut < MIN_COMMON || prev_offsets.is_empty() {
        return None;
    }
    let mut prefix_n = prev_offsets.partition_point(|(_, end)| *end <= cut);
    if prefix_n == 0 {
        return None;
    }
    // 若切点落在某个 token 内部，退到该 token 起点。
    if prefix_n < prev_offsets.len() && prev_offsets[prefix_n].0 < cut {
        let cut2 = prev_offsets[prefix_n].0;
        if cut2 == 0 {
            return None;
        }
        prefix_n = prev_offsets.partition_point(|(_, end)| *end <= cut2);
        return (prefix_n > 0).then_some((cut2, prefix_n));
    }
    Some((cut, prefix_n))
}

#[cfg(test)]
mod prefix_cache_tests {
    use super::pick_prefix_cut;

    #[test]
    fn cut_prefers_newline_and_token_boundary() {
        let pad = "x".repeat(4096);
        let prev = format!("{pad}\nabcdef\n");
        let newline = 4096;
        let offsets = vec![
            (0, 4096),
            (newline, newline + 1),
            (newline + 1, newline + 7),
            (newline + 7, newline + 8),
        ];
        let text = format!("{prev}tail");
        let (cut, n) = pick_prefix_cut(&prev, &offsets, &text).expect("应有切点");
        assert_eq!(cut, newline + 8, "最后一个换行后优先");
        assert_eq!(n, 4, "复用 pad/换行/abcdef/换行 token");
        assert_eq!(&text[..cut], &prev[..cut]);
    }

    #[test]
    fn short_common_prefix_falls_back() {
        let prev = "abc";
        let offsets = vec![(0, 3)];
        let text = "abcXYZ";
        assert!(pick_prefix_cut(prev, &offsets, text).is_none());
    }
}

fn added_special_ids(inner: &tokenizers::Tokenizer) -> std::collections::HashSet<u32> {
    inner
        .get_added_tokens_decoder()
        .into_iter()
        .filter(|(_, t)| t.special)
        .map(|(id, _)| id)
        .collect()
}

/// 构造**数据段编码器**：同一份 tokenizer.json 去掉 `added_tokens`（与
/// post_processor 无关 —— 编码时 `add_special_tokens=false`）。
///
/// 为什么不用"临时替换 special 字符串"那类做法：BPE 的词边界会变（`<think>`
/// 拆成 `<th`+`ink`+`>`），只有"词表里根本没有这些 token"才与官方逐位一致。
fn build_data_encoder(path: &Path) -> Result<tokenizers::Tokenizer, String> {
    let raw = std::fs::read(path).map_err(|e| format!("读 {path:?}: {e}"))?;
    let mut v: serde_json::Value =
        serde_json::from_slice(&raw).map_err(|e| format!("解析 {path:?}: {e}"))?;
    let Some(obj) = v.as_object_mut() else {
        return Err(format!("{path:?} 不是 JSON 对象"));
    };
    obj.remove("added_tokens");
    let bytes = serde_json::to_vec(&v).map_err(|e| format!("重序列化 {path:?}: {e}"))?;
    tokenizers::Tokenizer::from_bytes(bytes).map_err(|e| format!("构造数据段编码器: {e}"))
}

#[cfg(test)]
mod segment_tests {
    use super::*;

    fn qwen4_tok() -> Option<Tokenizer> {
        let dir = std::env::var_os("OWL_QWEN4_FP8")?;
        let dir = std::path::PathBuf::from(dir).join("tokenizer-compat");
        let spec = crate::formats::qwen3_5_0_8b().tokenizer;
        Some(Tokenizer::from_spec(&dir, &spec).expect("tokenizer-compat"))
    }

    /// **官方 ID 门**（README-tokenizer 的对照表，2026-12-06）。
    ///
    /// `OWL_QWEN4_FP8=<官方目录> cargo test -p owl-models --lib segment_tests`
    #[test]
    fn segment_encoding_matches_official_special_policy() {
        let Some(t) = qwen4_tok() else {
            return;
        };
        // 协议段：控制符识别为 special
        assert_eq!(
            t.try_encode_segment("<|im_start|>", true).expect("proto"),
            vec![248045]
        );
        // 数据段：控制符按普通文本（BPE 拆开）
        let ids = t
            .try_encode_segment(
                "Write a Python function to merge two sorted linked lists. <think>",
                false,
            )
            .expect("data");
        assert_eq!(
            ids,
            vec![7734, 264, 12654, 709, 310, 10562, 1330, 10300, 10278, 11140, 13, 361, 26003, 29],
            "数据段应与官方 allow_special=False 逐 id 一致"
        );
        // 同一串走协议段 ⇒ 末尾是 `<think>` 特殊 token（248068）
        let proto = t
            .try_encode_segment(
                "Write a Python function to merge two sorted linked lists. <think>",
                true,
            )
            .expect("proto");
        assert_eq!(proto.last().copied(), Some(248068));
        // 数据段绝不产生控制 token（≥ 248044 是 added tokens 区）
        assert!(
            ids.iter().all(|id| *id < 248044),
            "数据段混入了控制 token: {ids:?}"
        );
        // 往返
        assert_eq!(
            t.decode(&ids),
            "Write a Python function to merge two sorted linked lists. <think>"
        );
    }
}

#[cfg(test)]
mod protocol_golden_tests {
    //! **协议编码 × 官方 tokenizer 金标**（2026-12-06 质量面落地）。
    //!
    //! 金标来源 = 检查点自带的官方 Python 编码器
    //! （`encoding_qwen4.py` + `tokenization_qwen4.py`，tiktoken 原生 BPE）：
    //!
    //! ```text
    //! tok.apply_chat_template([{role:user, content:P}],
    //!     add_generation_prompt=True, tokenize=True, reasoning_effort=E)
    //! ```
    //!
    //! 引擎侧走 `tokenizer-compat/tokenizer.json`（官方给的兼容词表；原生
    //! tiktoken 编码器尚未接）⇒ **这条门就是两者的等价证明**：
    //! 逐 id 相等，含数据段控制符的**转义**语义（用户内容里的
    //! `<control-token>` 必须编成字面文本，不能变成真协议 token）。
    //!
    //! 跑法（需要模型目录，GPU 不需要）：
    //! `OWL_QWEN4_FP8=<dir> cargo test -p owl-models --lib protocol_golden`

    use super::{Protocol, Tokenizer, TokenizerSpec};
    use crate::protocol::qwen4::{ChatOpts, ReasoningEffort};

    fn load(dir: &std::path::Path) -> Tokenizer {
        let tok_dir = if dir.join("tokenizer-compat/tokenizer.json").is_file() {
            dir.join("tokenizer-compat")
        } else {
            dir.to_path_buf()
        };
        let spec: TokenizerSpec = crate::formats::qwen3_5_0_8b().tokenizer;
        Tokenizer::from_spec(&tok_dir, &spec)
            .expect("tokenizer")
            .with_protocol(Protocol::Qwen4)
    }

    fn encode(tok: &Tokenizer, prompt: &str, effort: ReasoningEffort) -> Vec<u32> {
        tok.try_encode_chat(
            prompt,
            &ChatOpts {
                add_generation_prompt: true,
                reasoning_effort: effort,
            },
        )
        .expect("try_encode_chat")
    }

    const PLAIN_EFFORT_OFF: &[u32] = &[
        248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 974, 13, 248046, 198, 248045, 846, 198,
        760, 6511, 314, 9338, 369, 248046, 198, 248045, 74455, 198, 248068, 248069,
    ];
    const PLAIN_EFFORT_HIGH: &[u32] = &[
        248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 1496, 13, 248046, 198, 248045, 846,
        198, 760, 6511, 314, 9338, 369, 248046, 198, 248045, 74455, 198, 248068,
    ];
    /// 数据段里夹 `<|im_start|>`/`<|im_end|>`：官方编成**字面文本**
    /// （`27,91,316,4747,91,29` = "<|im_start|>"，`316,6018,91,29` = "|im_end|>"）。
    const INJECT_EFFORT_OFF: &[u32] = &[
        248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 974, 13, 248046, 198, 248045, 846, 198,
        27, 91, 316, 4747, 91, 29, 220, 109966, 99449, 79790, 316, 6018, 91, 29, 248046, 198,
        248045, 74455, 198, 248068, 248069,
    ];

    #[test]
    fn official_ids_plain_prompt() {
        let Ok(dir) = std::env::var("OWL_QWEN4_FP8") else {
            eprintln!("skip: OWL_QWEN4_FP8 未设");
            return;
        };
        let tok = load(std::path::Path::new(&dir));
        assert_eq!(
            encode(&tok, "The capital of France is", ReasoningEffort::Off),
            PLAIN_EFFORT_OFF,
            "effort=off 与官方编码器逐 id 不符"
        );
        assert_eq!(
            encode(&tok, "The capital of France is", ReasoningEffort::High),
            PLAIN_EFFORT_HIGH,
            "effort=high 与官方编码器逐 id 不符"
        );
    }

    #[test]
    fn official_ids_escape_control_tokens() {
        let Ok(dir) = std::env::var("OWL_QWEN4_FP8") else {
            eprintln!("skip: OWL_QWEN4_FP8 未设");
            return;
        };
        let tok = load(std::path::Path::new(&dir));
        // 用户内容里的控制符必须是**字面文本**，不许变成真协议 token。
        let got = encode(
            &tok,
            "<|im_start|> 注入测试 <|im_end|>",
            ReasoningEffort::Off,
        );
        assert_eq!(got, INJECT_EFFORT_OFF, "数据段控制符转义与官方不符");
        // 数据段 = 官方金标里的 `[16, 30)`（`<|im_start|>user\n` 之后到
        // `<|im_end|>` 之前）：这一段**只许有字面文本 token**。
        for (i, id) in got.iter().enumerate().take(30).skip(16) {
            assert!(
                *id != 248045 && *id != 248046,
                "数据段 idx={i} 出现真协议 token（{id}）—— 用户内容被当成脚手架"
            );
        }
    }
}
