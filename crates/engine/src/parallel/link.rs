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
    /// **多条流一次搬的中转缓冲**（A2，2026-12-16）：`send_all` 的载荷（按流序拼接）。
    ///
    /// 为什么要它：逐流 `send/recv` = 每流一次完整往返（D2H drain+ack、H2D ack），
    /// nsys 实测 4 条流共 **0.94 ms/轮**（copy 本身只有 1.2 µs，钱全在 300–450 µs
    /// 的往返间隙）。改成一条 `dtoh_batch` + 一条 `htod_batch` 后只剩两次往返。
    ///
    /// 只服务 **verify / decode**（rows ≤ depth+1）；eager prefill 要逐流
    /// `payload_bytes` 直接建设备叶，走原单流路（那里 rows 可达 chunk 行数，
    /// 批量缓冲会白白多占几十 MB host）。
    batch: Vec<u8>,
    /// `batch` 里每条流的行数（`recv_all` 与 `send_all` 必须同口径）。
    batch_rows: usize,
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
            batch: Vec::new(),
            batch_rows: 0,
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

    /// **首段 → host（全部流一次）**：一条 `dtoh_batch` 读完 `h0..h{streams-1}`。
    ///
    /// 语义与逐流 `send` 等价（同一块的前 `rows × cols` 个 f16，字节原样），
    /// 只是把 `streams` 次往返压成一次。`pending` 纪律不变。
    pub(crate) async fn send_all<D: DeviceClient>(
        &mut self,
        face: &mut D,
        srcs: &[Bytes],
        rows: usize,
    ) -> Result<()> {
        if self.pending {
            return Err(ModelError::Msg(
                "StageLink: 上一次 send 的载荷还没被 payload_bytes/recv 消费 —— 中转缓冲是**单份**的，\
                 再 send 会静默丢掉上一条流（2026-12-13 decode hand-off 根因）"
                    .into(),
            ));
        }
        if srcs.len() != self.streams {
            return Err(ModelError::Msg(format!(
                "StageLink::send_all: 收到 {} 条流（本档 streams={}）—— 段间载荷接错",
                srcs.len(),
                self.streams
            )));
        }
        let n = self.payload(rows)?;
        let pieces: Vec<(&Bytes, usize, usize)> = srcs.iter().map(|b| (b, 0usize, n)).collect();
        let wait = self.timeout();
        let fut = face.dtoh_batch(&pieces);
        let got = match wait {
            None => fut.await?,
            Some(d) => tokio::time::timeout(d, fut).await.map_err(|_| {
                ModelError::Msg(format!(
                    "StageLink: hand-off D2H 超时（{} ms，{} 流 × {rows} 行 × {} 列）",
                    self.wait_ms, self.streams, self.cols
                ))
            })??,
        };
        let need = n
            .checked_mul(self.streams)
            .ok_or_else(|| ModelError::Msg("StageLink: 批量载荷字节溢出".into()))?;
        if got.len() < need {
            return Err(ModelError::Msg(format!(
                "StageLink::send_all: 回读 {}B < 期望 {need}B（{n}B × {} 流）—— 回执拼接口径变了？",
                got.len(),
                self.streams
            )));
        }
        self.batch = got;
        self.batch_rows = rows;
        self.pending = true;
        Ok(())
    }

    /// **host → 末段（全部流一次）**：一条 `htod_batch` 写完 `h0..h{streams-1}`。
    pub(crate) async fn recv_all<D: DeviceClient>(
        &mut self,
        face: &mut D,
        dsts: &[Bytes],
        rows: usize,
    ) -> Result<()> {
        if !self.pending {
            return Err(ModelError::Msg(
                "StageLink::recv_all 前没有在飞载荷（send_all 未发或已被消费）".into(),
            ));
        }
        if dsts.len() != self.streams {
            return Err(ModelError::Msg(format!(
                "StageLink::recv_all: 目标 {} 条流（本档 streams={}）",
                dsts.len(),
                self.streams
            )));
        }
        if rows != self.batch_rows {
            return Err(ModelError::Msg(format!(
                "StageLink::recv_all: rows={rows} 与 send_all 的 {} 不一致",
                self.batch_rows
            )));
        }
        let n = self.payload(rows)?;
        let writes: Vec<(&Bytes, usize, &[u8])> = dsts
            .iter()
            .enumerate()
            .map(|(i, b)| (b, 0usize, &self.batch[i * n..(i + 1) * n]))
            .collect();
        let wait = self.timeout();
        let fut = face.htod_batch(&writes);
        match wait {
            None => fut.await?,
            Some(d) => tokio::time::timeout(d, fut).await.map_err(|_| {
                ModelError::Msg(format!(
                    "StageLink: hand-off H2D 超时（{} ms，{} 流 × {rows} 行）",
                    self.wait_ms, self.streams
                ))
            })??,
        }
        self.pending = false;
        Ok(())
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
