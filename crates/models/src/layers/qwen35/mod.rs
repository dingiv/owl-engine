//! **Qwen3.5 族独有的层**（`formats::qwen35` 是它的规格/装载面）。
//!
//! 通用主干（`decoder` / `attention` / `gdn` / `mlp` / …）住 `layers/` 顶层；
//! 这里只放**只有 Qwen3.5 族用**的件。

/// 标准 pre-norm 解码层（`Full|Gdn` 双 mixer；Qwen3.5 主干 `Model` 与 27B MTP 用）。
pub mod decoder;
/// **GatedDeltaNet**（linear-attention mixer）—— Qwen3.5 族首创，
/// **Qwen4 直接继承**（`layers::qwen4` 里 `use` 本模块；Qwen4 30/40 层、27B 48/64 层）。
pub mod gdn;
/// 27B 的 **nextn 头**（`MtpPredictor`：`(h, emb) → fc → 1 层 Transformer → lm_head`）。
///
/// 与 Qwen4 内建 MTP（`layers::qwen4::mtp`）**结构不同**，两者不可混用。
pub mod mtp;
