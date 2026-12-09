//! **Qwen4 官方 chat 协议（分段编码）**（2026-12-06，L1 车道）。
//!
//! 语义真源 = 官方 `encoding_qwen4.py` 的 `Qwen4ChatEncoder`（**文本路径**）。
//! 与旧 `ChatFormat`（渲染成一整串再统一编码）的本质区别：
//!
//! ```text
//! 旧：render_string(msgs) -> encode(flat)            // 数据里的 <|im_start|> 会变控制符
//! 新：render_segments(msgs) -> 每段带 allow_special   // 脚手架段识别控制符，数据段绝不
//! ```
//!
//! 分段规则（与官方逐条对齐，文本 + 思考路径）：
//!
//! ```text
//! system    : SP(<|im_start|>system\n)  DT(content)  SP(<|im_end|>\n)
//! user      : SP(<|im_start|>user\n)    DT(content)  SP(<|im_end|>\n)
//! tool      : SP(<|im_start|>tool\n)    DT(content)  SP(\n<|im_end|>\n)
//! assistant : SP(<|im_start|>assistant\n)
//!             SP(<think>) DT(reasoning.strip()) SP(</think>)
//!             [DT(content.strip())] [tool_call 段...]
//!             SP(<|im_end|>) SP(\n)
//! gen       : SP(<|im_start|>assistant\n) SP(<think>)  [思考关 ⇒ SP(</think>)]
//! ```
//!
//! **控制符一律用转义拼**（源码里不出现裸尖括号串）：它们只是 tokenizer 的
//! 精确匹配目标，`\u{3c}`/`\u{3e}` 与字面量逐字节相同。
//!
//! 未接（下一刀）：tools 块、图片/视频/音频段、`preserve_thinking=False`
//! 的历史思考裁剪、`parse_assistant_response_ids`。这些都在同一返回类型上
//! 增量补齐，不改接口。

use crate::tokenizer::Tokenizer;

/// 一个待编码的连续片段。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EncodeSegment {
    pub text: String,
    /// `true` = 协议脚手架（识别控制 token）；`false` = 数据（绝不识别）
    pub allow_special: bool,
}

impl EncodeSegment {
    fn sp(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            allow_special: true,
        }
    }
    fn dt(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            allow_special: false,
        }
    }
}

/// 控制符（**转义拼**，与官方常量逐字节一致）。
pub mod tok {
    /// `<|im_start|>`
    pub const IM_START: &str = "\u{3c}|im_start|\u{3e}";
    /// `<|im_end|>`
    pub const IM_END: &str = "\u{3c}|im_end|\u{3e}";
    /// `<think>`
    pub const THINK_O: &str = "\u{3c}think\u{3e}";
    /// `</think>`
    pub const THINK_C: &str = "\u{3c}/think\u{3e}";
}

/// 思考档（官方 `xhigh|high|low|off`）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReasoningEffort {
    XHigh,
    High,
    Low,
    Off,
}

impl ReasoningEffort {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::XHigh => "xhigh",
            Self::High => "high",
            Self::Low => "low",
            Self::Off => "off",
        }
    }

    /// 官方 `THINKING_MAPPING` 的 `(enable_thinking=None, effort)` 行。
    /// `None`（= 不注入 effort 指令）只出现在"显式关思考但给了档"的组合，
    /// 文本路径用不到；这里保留完整语义。
    pub fn from_str(s: &str) -> Option<Self> {
        match s {
            "xhigh" => Some(Self::XHigh),
            "high" => Some(Self::High),
            "low" => Some(Self::Low),
            "off" => Some(Self::Off),
            _ => None,
        }
    }
}

/// 一条消息（文本路径；图片/工具在后续切片里增量加字段）。
#[derive(Clone, Copy, Debug)]
pub struct Msg<'a> {
    pub role: Role,
    pub content: &'a str,
    /// 历史 assistant 的思考内容（其它角色忽略）
    pub reasoning: Option<&'a str>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    System,
    User,
    Assistant,
    Tool,
}

/// 渲染选项（与官方签名同名同义）。
#[derive(Clone, Copy, Debug)]
pub struct ChatOpts {
    pub add_generation_prompt: bool,
    pub reasoning_effort: ReasoningEffort,
}

impl Default for ChatOpts {
    fn default() -> Self {
        Self {
            add_generation_prompt: false,
            reasoning_effort: ReasoningEffort::High,
        }
    }
}

/// 官方 `REASONING_INSTRUCTIONS` → 注入为首条 system。
pub fn reasoning_instruction(e: ReasoningEffort) -> String {
    format!("Reasoning effort is set to {}.", e.as_str())
}

/// 消息序列 → 分段（官方 `encode` 的文本路径）。
pub fn render_segments(msgs: &[Msg<'_>], opts: &ChatOpts) -> Vec<EncodeSegment> {
    let mut segs = Vec::with_capacity(msgs.len() * 4 + 5);
    // 官方：effort 指令**总是**作为首条 system 注入（`off` 也有；只有"显式关
    // 思考 + 给档"才没有，那条组合在文本路径不会出现）⇒ 用户自带 system 时
    // 会出现两条 system turn，与官方一致。
    let instruction = reasoning_instruction(opts.reasoning_effort);
    segs.push(EncodeSegment::sp(format!(
        "{}{}\n",
        tok::IM_START,
        "system"
    )));
    segs.push(EncodeSegment::dt(instruction));
    segs.push(EncodeSegment::sp(format!("{}\n", tok::IM_END)));

    for m in msgs {
        match m.role {
            Role::System => {
                segs.push(EncodeSegment::sp(format!(
                    "{}{}\n",
                    tok::IM_START,
                    "system"
                )));
                segs.push(EncodeSegment::dt(m.content));
                segs.push(EncodeSegment::sp(format!("{}\n", tok::IM_END)));
            }
            Role::User => {
                segs.push(EncodeSegment::sp(format!("{}{}\n", tok::IM_START, "user")));
                segs.push(EncodeSegment::dt(m.content));
                segs.push(EncodeSegment::sp(format!("{}\n", tok::IM_END)));
            }
            Role::Tool => {
                segs.push(EncodeSegment::sp(format!("{}{}\n", tok::IM_START, "tool")));
                segs.push(EncodeSegment::dt(m.content));
                segs.push(EncodeSegment::sp(format!("\n{}\n", tok::IM_END)));
            }
            Role::Assistant => {
                segs.push(EncodeSegment::sp(format!(
                    "{}{}\n",
                    tok::IM_START,
                    "assistant"
                )));
                segs.push(EncodeSegment::sp(tok::THINK_O));
                // 官方对历史思考做 `.strip()`；空 = 空 think 块
                let reasoning = m.reasoning.unwrap_or("").trim();
                segs.push(EncodeSegment::dt(reasoning));
                segs.push(EncodeSegment::sp(tok::THINK_C));
                let content = m.content.trim();
                if !content.is_empty() {
                    segs.push(EncodeSegment::dt(content));
                }
                segs.push(EncodeSegment::sp(tok::IM_END));
                segs.push(EncodeSegment::sp("\n"));
            }
        }
    }
    if opts.add_generation_prompt {
        segs.push(EncodeSegment::sp(format!(
            "{}{}\n",
            tok::IM_START,
            "assistant"
        )));
        segs.push(EncodeSegment::sp(tok::THINK_O));
        if opts.reasoning_effort == ReasoningEffort::Off {
            segs.push(EncodeSegment::sp(tok::THINK_C));
        }
    }
    segs
}

/// 分段 → token id（每段各按自己的 `allow_special` 编码）。
pub fn encode_segments(tok: &Tokenizer, segs: &[EncodeSegment]) -> Result<Vec<u32>, String> {
    let mut out = Vec::new();
    for s in segs {
        out.extend(tok.try_encode_segment(&s.text, s.allow_special)?);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn qwen4_tok() -> Option<Tokenizer> {
        let dir = std::env::var_os("OWL_QWEN4_FP8")?;
        let dir = std::path::PathBuf::from(dir).join("tokenizer-compat");
        let spec = crate::formats::qwen3_5_0_8b().tokenizer;
        Some(Tokenizer::from_spec(&dir, &spec).expect("tokenizer-compat"))
    }

    /// **官方 ID 门**：README-tokenizer 的完整对照表（2026-12-06）。
    ///
    /// `OWL_QWEN4_FP8=<官方目录> cargo test -p owl-models --lib protocol::qwen4`
    #[test]
    fn readme_example_ids_match() {
        let Some(tok) = qwen4_tok() else {
            return;
        };
        let user = "Write a Python function to merge two sorted linked lists. <think>";
        let segs = render_segments(
            &[Msg {
                role: Role::User,
                content: user,
                reasoning: None,
            }],
            &ChatOpts {
                add_generation_prompt: true,
                reasoning_effort: ReasoningEffort::High,
            },
        );
        let ids = encode_segments(&tok, &segs).expect("encode");
        // README 期望（248045/248046 = 协议控制符；248068 = <think>）
        let want: Vec<u32> = vec![
            248045, 8678, 198, // <|im_start|> system \n
            24342, 286, 4879, 369, 716, 310, 1496, 13, // Reasoning effort is set to high.
            248046, 198, // <|im_end|> \n
            248045, 846, 198, // <|im_start|> user \n
            7734, 264, 12654, 709, 310, 10562, 1330, 10300, 10278, 11140, 13, 361, 26003, 29,
            248046, 198, // <|im_end|> \n
            248045, 74455, 198,    // <|im_start|> assistant \n
            248068, // <think>
        ];
        assert_eq!(ids, want, "官方 ID 门失败");
        // 数据段里的 think 不能变成控制 token
        // user 数据段恰好落在 [16, 30)
        assert_eq!(
            &ids[16..30],
            &[7734, 264, 12654, 709, 310, 10562, 1330, 10300, 10278, 11140, 13, 361, 26003, 29]
        );
    }

    /// 思考关：generation prompt 预填空 think 块。
    #[test]
    fn thinking_off_prefills_empty_think() {
        let Some(tok) = qwen4_tok() else {
            return;
        };
        let segs = render_segments(
            &[Msg {
                role: Role::User,
                content: "hi",
                reasoning: None,
            }],
            &ChatOpts {
                add_generation_prompt: true,
                reasoning_effort: ReasoningEffort::Off,
            },
        );
        let ids = encode_segments(&tok, &segs).expect("encode");
        // 尾部 = \n | <think> | </think>（后两个是控制符）
        let tail = &ids[ids.len() - 2..];
        assert!(
            tail.iter().all(|id| *id >= 248044),
            "尾部应为空 think 块的控制符: {tail:?}"
        );
    }
}
