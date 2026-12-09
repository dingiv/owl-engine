//! **段间 hand-off**（Layer Split / PP；2026-12-13 M2）。
//!
//! 载荷 = 4 条 HC 流（`[T, hc*hidden]` F16）。语义：
//! - 首段图把 4 条流写成 4 个输出块 ⇒ [`StageLink::send`] 逐块 D2H；
//! - 末段图把它们读成 4 个输入叶 ⇒ [`StageLink::recv`] 逐块 H2D。
//!
//! **为什么走 host bounce**：v1 不依赖 P2P/BAR1（跨卡 D2D 要 peer alias），
//! 而 T=1 的载荷只有 16 KiB、verify m=5 也只有 80 KiB —— 往返成本 ~20–40 µs
//! 相对 9.9 ms 的步时可忽略。P2P 直拷是以后的性能项，不是前置。
//!
//! 语义等价性：f16 字节原样搬运，**不经任何算术** ⇒ 与单卡逐位相同。

use std::time::Duration;

use owl_iface::contract::{Bytes, DeviceClient, ModelError};

use crate::Result;

/// 段间载荷的中转缓冲（每段一份；`cols` = `hc*hidden`）。
pub(crate) struct StageLink {
    /// 复用缓冲（避免每步分配）；内容 = 最近一次 `send` 的载荷。
    buf: Vec<u8>,
    /// 每行的 f16 列数 = `hc * hidden`。
    cols: usize,
    /// 流的条数（Qwen4 = hc = 4；每个流一个 `h{i}` 槽）。
    streams: usize,
    /// 单次 hand-off 的等待上限（毫秒；0 = 不限）。
    wait_ms: u64,
    /// **在飞载荷标记**：`send` 置位，`payload_bytes`/`recv` 消费。
    ///
    /// 为什么加（2026-12-13 实测根因）：缓冲只有**一份**，而 decode 的
    /// hand-off 曾写成「4 次 `send` 之后再 4 次 `recv`」⇒ 四次 D2H 把缓冲
    /// 反复覆盖，末段 4 个输入叶全拿到**最后一条流**（h3）。症状 = prefill
    /// 逐位同（那边每次 `send` 立刻 `from_host` 拷贝）、decode 从段入口第一层
    /// 就偏，且偏差随末段层数增大。这里把它变成**结构拒发**：两次 `send`
    /// 之间不消费载荷 = 静默丢流，必须响亮报错。
    pending: bool,
}

impl StageLink {
    /// **每条流**一行 = `hidden` 个 f16；`cap_rows` = 单条流的最大行数
    /// （prefill chunk / verify depth+1 取大者）。4 条流**逐条**收发（各一次
    /// `send/recv`），所以缓冲只按单条流算。
    pub(crate) fn new(streams: usize, hidden: usize, cap_rows: usize, wait_ms: u64) -> Self {
        assert!(
            streams > 0 && hidden > 0 && cap_rows > 0,
            "StageLink: streams/hidden/cap_rows 必须 > 0"
        );
        Self {
            buf: vec![0u8; hidden * cap_rows * 2],
            cols: hidden,
            streams,
            wait_ms,
            pending: false,
        }
    }

    /// 流条数（= `hc`；每流一个 `h{i}` 槽）。
    pub(crate) fn streams(&self) -> usize {
        self.streams
    }

    pub(crate) fn bytes(&self) -> usize {
        self.buf.len()
    }

    pub(crate) fn cols(&self) -> usize {
        self.cols
    }

    fn payload(&self, rows: usize) -> Result<usize> {
        if rows == 0 {
            return Err(ModelError::Msg("StageLink: rows = 0".into()));
        }
        let n = rows
            .checked_mul(self.cols)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| ModelError::Msg("StageLink: 载荷字节溢出".into()))?;
        if n > self.buf.len() {
            return Err(ModelError::Msg(format!(
                "StageLink: 载荷 {n}B ({rows} 行 × {} 列 × 2B) 超过缓冲 {}B —— \
                 boot 的 cap_rows 按 max(chunk, depth+1) 定，说明本档 chunk/depth 超了",
                self.cols,
                self.buf.len()
            )));
        }
        Ok(n)
    }

    fn timeout(&self) -> Option<Duration> {
        (self.wait_ms > 0).then(|| Duration::from_millis(self.wait_ms))
    }

    /// 最近一次 `send` 的载荷（前 `rows` 行；供 eager prefill 直接建设备叶）。
    ///
    /// **消费语义**：调用后缓冲可被下一次 `send` 覆盖（调用方必须已拷贝走）。
    pub(crate) fn payload_bytes(&mut self, rows: usize) -> Result<&[u8]> {
        if !self.pending {
            return Err(ModelError::Msg(
                "StageLink: payload_bytes 前没有在飞载荷（send 未发或已被消费）".into(),
            ));
        }
        let n = self.payload(rows)?;
        self.pending = false;
        Ok(&self.buf[..n])
    }

    /// **首段 → host**：把输出块的前 `rows × cols` 个 f16 读进中转缓冲。
    pub(crate) async fn send<D: DeviceClient>(
        &mut self,
        face: &mut D,
        src: &Bytes,
        rows: usize,
    ) -> Result<()> {
        if self.pending {
            return Err(ModelError::Msg(
                "StageLink: 上一次 send 的载荷还没被 payload_bytes/recv 消费 —— 中转缓冲是**单份**的，\
                 再 send 会静默丢掉上一条流（2026-12-13 decode hand-off 根因）"
                    .into(),
            ));
        }
        let n = self.payload(rows)?;
        let wait = self.timeout();
        let fut = face.dtoh_at(src, 0, &mut self.buf[..n]);
        match wait {
            None => fut.await?,
            Some(d) => tokio::time::timeout(d, fut).await.map_err(|_| {
                ModelError::Msg(format!(
                    "StageLink: hand-off D2H 超时（{} ms，{rows} 行 × {} 列）",
                    self.wait_ms, self.cols
                ))
            })??,
        }
        self.pending = true;
        Ok(())
    }

    /// **host → 末段**：把中转缓冲的前 `rows × cols` 个 f16 写进输入叶。
    pub(crate) async fn recv<D: DeviceClient>(
        &mut self,
        face: &mut D,
        dst: &Bytes,
        rows: usize,
    ) -> Result<()> {
        if !self.pending {
            return Err(ModelError::Msg(
                "StageLink: recv 前没有在飞载荷（send 未发或已被消费）".into(),
            ));
        }
        let n = self.payload(rows)?;
        let wait = self.timeout();
        let fut = face.htod_borrowed(dst, 0, &self.buf[..n]);
        match wait {
            None => fut.await?,
            Some(d) => tokio::time::timeout(d, fut).await.map_err(|_| {
                ModelError::Msg(format!(
                    "StageLink: hand-off H2D 超时（{} ms，{rows} 行 × {} 列）",
                    self.wait_ms, self.cols
                ))
            })??,
        }
        self.pending = false;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::StageLink;

    #[test]
    fn payload_bounds_are_loud() {
        let mut l = StageLink::new(4, 2048, 2048, 0);
        assert_eq!(l.bytes(), 2048 * 2048 * 2, "缓冲只按单条流");
        assert!(l.payload(1).is_ok());
        assert!(l.payload(2048).is_ok());
        assert!(l.payload(2049).is_err(), "超缓冲必须响亮拒");
        assert!(l.payload(0).is_err(), "0 行必须拒");
        // 单缓冲纪律：没有在飞载荷时消费 = 拒。
        assert!(l.payload_bytes(1).is_err(), "未 send 就取载荷 = 拒");
    }
}
