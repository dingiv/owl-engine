//! Engine 的 transfer 功能子模块（2026-11-30 自 running.rs 按功能拆分）。
//!
//! 方法仍以 `Engine` 的 impl 形式存在；状态归属见 `running/mod.rs`
//! 与 `spec/draft_ring.rs`、`mem/host_runtime.rs`。

use super::*;

impl<D: DeviceClient> Engine<D> {
    /// **boot 后预热 pinned staging 池**(2026-10-27)。
    ///
    /// 预算 = 池总量(`slots_total × block_bytes`):选择层一次下沉最多搬
    /// "池内全部页"(64k 档实测 1881 MiB),而不预热的代价是
    /// `cudaHostAlloc(1.8 GiB) ≈ 600 ms` **占着 server 命令线程** —— 当时排队的
    /// 视图页表写/下一个 chunk 入队全部干等(实测 `select.view` 965 ms)。
    /// 稳态发生第一次越池时再付这笔 = 单次 TTFT 多 0.6 s。
    ///
    /// 只在"部分驻留档"开(其它档没有下沉腿);默认无操作面也会返回 (0,0)
    /// —— 日志把数报出来,不静默。
    pub(crate) async fn prewarm_pinned_staging(&mut self) -> Result<()> {
        if !self.boot.cfg.knobs.select_partial {
            return Ok(());
        }
        let st = self.memory.kv_block_stats();
        let bytes = st
            .slots_total
            .saturating_mul(st.block_bytes)
            .min(4usize << 30);
        if bytes == 0 {
            return Ok(());
        }
        let (made, have) = self
            .device
            .dev
            .graphs
            .session
            .face_mut()
            .prewarm_pinned(bytes)
            .await?;
        owl_shared::log_warn!(
            "store",
            "pinned staging 预热:目标 {} MiB → 新建 {made} 桶 / 已有 {have} 桶",
            bytes >> 20
        );
        Ok(())
    }
}
