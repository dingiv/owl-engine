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

/// Tokenizer(编解码 + eos 判定 + chat 包装;家族事实经声明注入)
pub struct Tokenizer {
    inner: tokenizers::Tokenizer,
    /// 终止 token 族(由注入的特殊 token 名解析;生成循环遇任一即停)
    eos_ids: Vec<u32>,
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
        Self {
            inner,
            eos_ids,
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
        Ok(Self {
            inner,
            eos_ids,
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

    /// **prompt 是否已是完整 chat 模板文本**（服务层先渲染模板、再交引擎）。
    ///
    /// 引擎侧原本只认 Qwen 的 `<|im_start|>`；Spark 的模板标记是
    /// `<｜start▁of▁sentence｜>` ⇒ 会被二次 `chat_wrap`（实测首 token 全错）。
    /// 判据改用本模型 `ChatFormat` 的 `im_open`，与家族声明同源。
    pub fn is_chat_rendered(&self, text: &str) -> bool {
        text.contains(&self.fmt.im_open) || text.contains(&self.fmt.assistant_open)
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
