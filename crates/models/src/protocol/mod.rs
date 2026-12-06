//! **chat 协议（分段编码）**。
//!
//! 与 `tokenizer::ChatFormat`（前后缀对）并存：`ChatFormat` 是"渲染成整串
//! 再统一编码"的通用旧面，新协议按官方**分段**语义（脚手架段识别控制符、
//! 数据段绝不）编码。哪个家族用哪个由 loader 的 `TokenizerSpec` 决定。
//!
//! 现有实现：`qwen4`（文本 + 思考路径）。

pub mod qwen4;

pub use qwen4::{ChatOpts, EncodeSegment, Msg, ReasoningEffort, Role};
