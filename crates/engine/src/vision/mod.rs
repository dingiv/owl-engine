//! **视觉域**:引擎侧 VLM 请求态 + 视觉塔输出缓存,以及图像段的**前缀无感删除**
//! (host 纯函数面:识别 / 页对齐 pad / 自证)。
//!
//! 本目录是 **host 纯函数面**（识别 / 页对齐 pad / 位置自证）；盘层快照收尾在
//! `mem/store_ops/snapshot.rs`，决策票在 `sched/scheduler.rs`。
//!
//! 视觉塔本身的层实现在 `owl-models`;tower 的注意力核走 `cu/flash_attn`(FA2 hdim72)。
//! 缓存失效三层的受控实验见 `docs/llama.cpp/mtmd-hybrid-缓存失效-排查实录.md`。

mod block_tags;
mod img_evict;
mod vlm;

pub(crate) use block_tags::*;
pub(crate) use img_evict::*;
pub(crate) use vlm::*;
