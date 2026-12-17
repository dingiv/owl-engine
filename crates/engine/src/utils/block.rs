//! 池块清零原语。

use owl_iface::contract::{Bytes, DeviceClient, Dtype, ModelError};
use owl_models::TensorOps;

type Result<T> = std::result::Result<T, ModelError>;

/// **把一块池张量整块清零**（设备 memset；`Bytes` 由块 id 现拼）。
///
/// 为什么要有这个口：QSA 的 `carry/carry_len`（跨 chunk raw-K tail）与
/// `compressed`（压缩组键）都是**池内常驻小账** —— boot 时清零，但**跨会话
/// 复用**。新序列必须从 0 起步，否则 `prepare_compress` 会把**上一任会话的
/// 尾 K** 补进本序列的第一个压缩组：目标侧 hidden 轻微不同（argmax 通常不变，
/// 但 `mtp_h` 变 ⇒ 草稿 AL 随 boot/前序请求摇摆，实测 0.886~0.932）。
///
/// 语义 = "清零这一块"；非池块叶 = 结构失守，**响亮拒**（不静默跳过）。
pub(crate) async fn zero_pool_block<D: DeviceClient>(
    face: &mut D,
    t: &TensorOps,
    what: &str,
) -> Result<()> {
    use owl_models::ops::PlanNode as _;
    let n: usize = t.shape().iter().product();
    let bytes = n * t.dtype().size_bytes();
    let id = match t.op() {
        owl_models::ops::Op::Block { id } => *id,
        _ => {
            return Err(ModelError::EngineInvariant {
                what: format!("zero_pool_block({what}): 不是池块叶（池契约变更？）"),
            })
        }
    };
    face.memset_zero(&Bytes::new(id, bytes, Dtype::U8, 2), bytes)
        .await
}

/// **非阻塞版 [`zero_pool_block`]**（2026-12-16 M5-c）：同语义、**不等回执**。
///
/// 为什么必须有一个非阻塞口：`memset_zero` 走 `submit(..).await`，而 `MemsetZero`
/// 的 ack 落点 = **该流排到此处的全部前序工作** ⇒ 在 prefill chunk 之后清草稿
/// carry（`[nb, states, 1, idx_dim]` 的压缩组键等，256 KB 量级）会白等整条 chunk
/// 流水（实测 `prefill.mtp.ext.zero` p50 **16.4 ms**，纯等待）。
///
/// 安全性：写走 `UpStream::Compute`，消费方（MTP 前向的核）也在 COMPUTE 流上 ⇒
/// 同流 FIFO 已结构性保序；错误由下一个 chunk 边界的 `settle_pending_writes` 上抛。
pub(crate) async fn zero_pool_block_queued<D: DeviceClient>(
    face: &mut D,
    t: &TensorOps,
    what: &str,
) -> Result<()> {
    use owl_models::ops::PlanNode as _;
    let n: usize = t.shape().iter().product();
    let bytes = n * t.dtype().size_bytes();
    let id = match t.op() {
        owl_models::ops::Op::Block { id } => *id,
        _ => {
            return Err(ModelError::EngineInvariant {
                what: format!("zero_pool_block_queued({what}): 不是池块叶（池契约变更？）"),
            })
        }
    };
    face.write_bytes_on_queued(
        owl_iface::contract::UpStream::Compute,
        &Bytes::new(id, bytes, Dtype::U8, 2),
        0,
        vec![0u8; bytes],
    )
    .await
}

