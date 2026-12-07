//! **GGUF 内嵌 PLE 大表**（2026-12-13，Qwen4 GGUF 点火）。
//!
//! Qwen4 的 GGUF 把 PLE 表放在 `per_layer_token_embd.weight`（160,003,584 行 ×
//! `ple_embed_dim` 维，**IQ4_NL 块**，32 元素/块、18 B/块）。与 HF 档的
//! 「128 个 F8_E4M3 shard + 一个全局 scale」不同，这里**没有 scale**，
//! 解量化必须按块做。
//!
//! 纪律（用户裁决 2026-12-13：不在 CPU 上解码/切数组）：
//! - host 只做**行字节搬运**（`memcpy` 需要的那 `T×heads` 行，每行
//!   `dim/32×18` B；T=1024/16 头/128 维 ⇒ ~1.2 MiB）；
//! - 反量化在**设备核** `gguf.dequant_rows`（与 embed 查表同一条核）上做。
//!
//! 只读；不做 LRU/预取（页由内核 page cache 管）。行号越界 = 结构化错误。

use std::path::Path;

use owl_iface::contract::ModelError;
use owl_models::formats::qwen4_gguf_source::Qwen4GgufSource;

/// GGUF 版 PLE 表句柄（自有 mmap；`Drop` = munmap）。
pub(crate) struct GgufPleTable {
    src: Qwen4GgufSource,
    rows: u64,
    dim: usize,
    row_bytes: usize,
    ty: owl_models::formats::gguf::GgmlTy,
}

impl GgufPleTable {
    /// 打开**首片**并核对表几何（`dim` = 期望的 `ple_embed_dim`）。
    pub(crate) fn open(first_shard: &Path, dim: usize) -> Result<Self, ModelError> {
        let src = Qwen4GgufSource::open(first_shard)?;
        let (rows, got_dim, ty, row_bytes) = src.ple_facts()?;
        if dim != 0 && got_dim != dim {
            return Err(ModelError::Msg(format!(
                "PLE(gguf): 表宽 {got_dim} ≠ cfg.head_dim {dim}"
            )));
        }
        Ok(Self {
            src,
            rows,
            dim: got_dim,
            row_bytes,
            ty,
        })
    }

    pub(crate) fn rows(&self) -> u64 {
        self.rows
    }
    pub(crate) fn dim(&self) -> usize {
        self.dim
    }
    pub(crate) fn row_bytes(&self) -> usize {
        self.row_bytes
    }
    pub(crate) fn ty(&self) -> owl_models::formats::gguf::GgmlTy {
        self.ty
    }
    pub(crate) fn bytes(&self) -> usize {
        self.rows as usize * self.row_bytes
    }

    /// **按行号 gather 原始块字节**（`ids.len() × row_bytes`，零解码）。
    pub(crate) fn gather_blocks(&self, ids: &[u32], out: &mut [u8]) -> Result<(), ModelError> {
        let need = ids.len() * self.row_bytes;
        if out.len() < need {
            return Err(ModelError::Msg(format!(
                "PLE(gguf) gather: 目标 {}B < 需 {need}B",
                out.len()
            )));
        }
        for (i, id) in ids.iter().enumerate() {
            if *id as u64 >= self.rows {
                return Err(ModelError::Msg(format!(
                    "PLE(gguf) gather: 行号 {id} 越界（表 {} 行）",
                    self.rows
                )));
            }
            let lo = *id as u64;
            let bytes = self.src.ple_rows_bytes(lo, lo + 1)?;
            out[i * self.row_bytes..(i + 1) * self.row_bytes].copy_from_slice(bytes);
        }
        Ok(())
    }
}
