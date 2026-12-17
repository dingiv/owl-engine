//! **大块 H2D 探针**（2026-12-11 启动提速）：pinned 128 MiB → 显存，逐块
//! `htod_borrowed`（与 GGUF 专家 bank 的播种同一条路），报 GB/s 与逐块延迟。
//!
//! 为什么要它：装载日志里 GGUF bank 的 DMA 只有 ~1.1 GB/s，而同机裸
//! `cudaMemcpyAsync` 微基准是 6.5 GB/s ⇒ 差额在"每发一次命令 + 一次流同步"
//! 这条路上，不在链路。这个探针把 loader 摘掉，只留 client/server 契约。
//!
//! 跑法：`CUDA_DEVICE_ORDER=PCI_BUS_ID OWL_TEST_DEVICE=81:00.0 cargo test --release \
//!   -p owl-cuda --test h2d_big_probe -- --nocapture --ignored`

use owl_cuda::{
    test_device_ordinal, DeviceClient as _, DeviceSelector, Dtype, GpuClient, GpuServer,
};
use std::time::Instant;

#[ignore = "bench: 大块 H2D 带宽（启动提速口径）"]
#[tokio::test]
async fn h2d_big_pinned() {
    if owl_cuda::test_device_bdf().is_none() {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    }
    const PIECE: usize = 128 << 20;
    const PIECES: usize = 64; // 8 GiB
    let (tx, rx) = std::sync::mpsc::channel::<owl_cuda::Command>();
    let server = GpuServer::new(rx, DeviceSelector::Ordinal(test_device_ordinal()), None);
    let mut client = GpuClient::new(tx);
    std::thread::Builder::new()
        .spawn(move || server.run().expect("server run"))
        .unwrap();
    client.sync().await.unwrap();

    let (stage_blk, addr) = client
        .host_alloc(PIECE, "probe.stage".to_string())
        .await
        .expect("host_alloc");
    let _ = stage_blk;
    let stage: &mut [u8] = unsafe { std::slice::from_raw_parts_mut(addr as *mut u8, PIECE) };
    stage.fill(0xAB);

    let dst = client
        .alloc_uninit(Dtype::U8, PIECES * PIECE, "probe.dst")
        .await
        .expect("alloc");

    let mut lat = Vec::with_capacity(PIECES);
    let t_all = Instant::now();
    for i in 0..PIECES {
        let t = Instant::now();
        client
            .htod_borrowed(&dst, i * PIECE, stage)
            .await
            .expect("htod_borrowed");
        lat.push(t.elapsed().as_secs_f64() * 1e3);
    }
    let sec = t_all.elapsed().as_secs_f64();
    lat.sort_by(|a, b| a.total_cmp(b));
    eprintln!(
        "[h2d] pinned {PIECE}MiB × {PIECES} = {:.1} GiB / {:.2}s = {:.2} GB/s ‖ 逐块 min/p50/max {:.1}/{:.1}/{:.1}ms",
        (PIECES * PIECE) as f64 / (1u64 << 30) as f64,
        sec,
        (PIECES * PIECE) as f64 / 1e9 / sec,
        lat[0],
        lat[lat.len() / 2],
        lat[lat.len() - 1],
    );
}
