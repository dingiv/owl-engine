//! **PLE 表的落地句柄**（`[store.ple] table` 的运行时面）。
//!
//! 两种实现：
//! - `Pinned`：一整块 `cuMemHostAlloc(MAPPED|PORTABLE)` 段，GPU 查表核按
//!   UVA 直读（零 H2D；不可换出）；
//! - `Mmap`：检查点 shard 的只读 mmap，行按需触页；每步 host gather
//!   `T×heads` 行（`dim` 字节/行）→ f16 → `htod` 进 `ple_emb` 槽
//!   （每步 2–4 MiB）。
//!
//! 边界：本类型只描述“表在哪、怎么读”，不做 LRU/预取（mmap 的页由内核
//! page cache 管）；设备核仍只认 pinned 档，mmap 档的 gather 是 host 侧。

use owl_iface::contract::{Bytes, ModelError};
use owl_models::formats::ple_mmap::PleMmapTable;

use super::ple_host::PleHostTable;

/// PLE 表的运行时句柄。
pub(crate) enum PleTable {
    Pinned(PleHostTable),
    Mmap(PleMmapTable),
}

impl From<PleHostTable> for PleTable {
    fn from(v: PleHostTable) -> Self {
        Self::Pinned(v)
    }
}

impl From<PleMmapTable> for PleTable {
    fn from(v: PleMmapTable) -> Self {
        Self::Mmap(v)
    }
}

impl PleTable {
    pub(crate) fn rows(&self) -> u64 {
        match self {
            Self::Pinned(t) => t.rows(),
            Self::Mmap(t) => t.rows(),
        }
    }

    pub(crate) fn dim(&self) -> usize {
        match self {
            Self::Pinned(t) => t.dim(),
            Self::Mmap(t) => t.dim(),
        }
    }

    pub(crate) fn scale(&self) -> f32 {
        match self {
            Self::Pinned(t) => t.scale(),
            Self::Mmap(t) => t.scale(),
        }
    }

    /// 逻辑字节数（诊断/日志；mmap 档不是 RSS）。
    pub(crate) fn bytes(&self) -> usize {
        match self {
            Self::Pinned(t) => t.bytes(),
            Self::Mmap(t) => t.bytes(),
        }
    }

    pub(crate) fn kind(&self) -> &'static str {
        match self {
            Self::Pinned(_) => "pinned",
            Self::Mmap(_) => "mmap",
        }
    }

    /// pinned 档的设备别名块（mmap 档没有；查表核只对 pinned 发射）。
    pub(crate) fn block(&self) -> Option<Bytes> {
        match self {
            Self::Pinned(t) => Some(t.block()),
            Self::Mmap(_) => None,
        }
    }

    /// pinned 档的 host 地址（TP 对端 attach 用；mmap 档每 rank 各自映射）。
    pub(crate) fn host_addr(&self) -> Option<u64> {
        match self {
            Self::Pinned(t) => Some(t.host_addr()),
            Self::Mmap(_) => None,
        }
    }

    pub(crate) fn pinned(&self) -> Option<&PleHostTable> {
        match self {
            Self::Pinned(t) => Some(t),
            Self::Mmap(_) => None,
        }
    }

    /// mmap 档的 host gather（f16 LE；布局 = `[ids.len(), dim]` 行主序）。
    ///
    /// pinned 档不提供（它走 GPU 查表核）——调用方按 [`Self::kind`] 分派。
    pub(crate) fn gather_f16(&self, ids: &[u32], out: &mut [u8]) -> Result<(), ModelError> {
        match self {
            Self::Pinned(_) => Err(ModelError::Msg(
                "PLE: pinned 档不做 host gather（GPU 查表核直读 UVA）".into(),
            )),
            Self::Mmap(t) => t.gather_f16(ids, out),
        }
    }
}
