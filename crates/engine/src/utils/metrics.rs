//! 引擎观测打点 / 时间小工具。



/// E5-M5 spec 分相探针(owl-metrics 直用 API:release 恒开,热路径每轮
/// ~8 条环形推入 ≈ µs 级;/debug/metrics 查询。宏是 debug-only,装载域
/// 「直用 API」双轨纪律的 server 侧复刻)
pub(crate) fn mrec(tag: &str, dur: std::time::Duration) {
    owl_shared::metrics::with_metrics_store(|s| {
        s.timer_record_tag(tag, dur, file!(), line!());
    });
}
/// **时间轴锚点**（2026-12-16 M5-d）：记"距参考点多少 ms"，而不是一段时长。
///
/// 为什么要它：PP 的 verify/decode 是"首段 → 搬运 → 末段"的串行链，光看时长分不清
/// 「两张卡的忙碌区间」与「中间的空气」——把各事件**相对轮首**的偏移打出来，
/// p50 拼回去就是一条时间轴（卡1 忙 [x,y]、卡2 忙 [y',z]、气泡 y'-y）。
pub(crate) fn mrec_at(tag: &str, t0: &std::time::Instant) {
    mrec(tag, t0.elapsed());
}
pub(crate) fn mcnt(tag: &str, n: u64) {
    owl_shared::metrics::with_metrics_store(|s| s.counter_add(tag, n, file!(), line!()));
}
/// 事实计数器(E5-DF4 崩坏排查):per-boot 命名空间记事实值
/// (token id / m / pos……counter 累计语义下每 tag 只记一次 = 事实值)
pub(crate) fn mfact(boot: u64, fact: &str, v: u64) {
    // **置值语义**(`counter_set`)而非累加:S4 ⑤-K3 起双 rank 会各写一次同名事实
    // (AR 之后两侧同值 ⇒ 幂等);累加会让 63 位 checksum 当场溢出(实测定谳)。
    owl_shared::metrics::with_metrics_store(|s| {
        s.counter_set(&format!("b{boot}.{fact}"), v, file!(), line!());
    });
}


// ── 时间锚点 ────────────────────────────────────────────────────────

/// 单调毫秒（`SystemTime`；时钟回拨兜底为 0 —— 只用于排队时长/诊断，不参与语义）
pub(crate) fn now_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}
