//! PLE(Qwen4Exp n-gram embedding)—— **vLLM 参考实现的忠实移植**。
//!
//! 来源(逐函数对应):
//! - `vllm/models/qwen4_exp/nvidia/ngram_embedding.py`:
//!   `Qwen4ExpNGramEmbedding`(splitmix64 乘子 / prime 分桶 / EOS 段边界 /
//!   n-gram id 生成);
//! - `vllm/models/qwen4_exp/common/ops/ple.py`:
//!   `ple_gate`(逐 branch RMSNorm + 符号平方根门控)与 `ple_conv`
//!   (dilation = ngram_size 的 depthwise short conv + SiLU);
//! - `vllm/models/qwen4_exp/nvidia/ple_layer.py`:
//!   `Qwen4ExpPLELayer`(kv_proj / gate / conv / residual 的拼装顺序)。
//!
//! 本模块是 **P1 纯 CPU 参考面**:不做设备分配、不碰 TensorOps、不决定
//! 装载策略。它的唯一职责是把 vLLM 的语义钉成可逐位对拍的 Rust 函数,
//! 供后续 P2(host FP8 表 + UVA 查表核)与 P3(PLE 层接线)引用。
//!
//! # 为什么先做 CPU 参考
//!
//! PLE 有两个最容易抄错的地方:
//! 1. **整数域**:`splitmix64` → 乘子 → `wrapping_mul` → XOR → floored
//!    modulo;PyTorch int64 溢出是回绕,Python 的 `%` 是 floored,二者
//!    合起来等价于 Rust 的 `wrapping_mul` + `rem_euclid`;
//! 2. **EOS 段边界**:n-gram 不跨 EOS;当前 token 是 EOS、或前驱是 EOS
//!    时,缺失位置补 `eos_token_id`,且更老的位置全部补 eos。
//!
//! 这两处一旦抄错,后期只会表现为「能跑但 AL 低」,极难定位。黄金向量
//! 在 `crates/models/tests/fixtures/ple_golden.json`,由
//! `crates/models/src/layers/qwen4/ple/golden.py`(同一份语义的 Python 移植)生成。
//!
//! # 进度(P2/P3 已落)
//!
//! - **P2**:host pinned FP8 表(`engine::mem::ple_host::PleHostTable`)+ UVA
//!   查表核 `owl_ple_lookup_fp8`(表在 host,零显存;GPU/CPU 逐位一致);
//! - **P3**:gate / short-conv 的 GPU 核 + `models::layers::qwen4::ple::PleLayer`
//!   容器(本模块的 `ple_gate` / `DilatedConvState` 是它们的算术真源与
//!   对拍锚);
//! - **P4(未做)**:官方 BF16 checkpoint 的 128 个 shard 流式装载 / 在线
//!   量化缓存、PLE 层插入 `DecoderLayer` 序列、conv 状态入 StatePool、
//!   spec 回滚。
//!
//! 这些都不改变本模块的语义;本模块是它们的唯一算术真源。

pub mod config;
pub mod fp8;
pub mod hash;
pub mod math;
pub mod table;

pub use config::PleCfg;
pub use hash::{ngram_ids, NgramLayout};
pub use math::{ple_gate, DilatedConvState};
pub use table::PleTable;
