//! **swap 通道隔离速度门**（2026-12-03）。
//!
//! 只测 engine 侧 `DeviceClient::swap` 的 D2H/H2D 通道，不启动模型：
//! - 一批 = `batch` 个 542720B 块；
//! - Out + In 各测一次，报告 GB/s（每方向）；
//! - 覆盖 batch = 1 / 8 / 16 / 32 / 128，观察固定税与带宽饱和。
//!
//! ```bash
//! OWL_SWAP_BENCH_DEV=1 cargo test -p owl-engine --test swap_io_speed -- --ignored --nocapture
//! ```

use std::time::Instant;

use owl_cuda::{DeviceClient as _, DeviceSelector, GpuClient};
use owl_iface::contract::{Bytes, ConnSlot, Dtype, SwapDir, SwapPiece};
use owl_store::protocol::{HostBlock, SlotTable};

const BLOCK_BYTES: usize = 542_720; // 32 tok × 16960B（当前主池单块）
const ITERS: usize = 20;

async fn run_batch(face: &mut GpuClient, batch: usize, iters: usize) -> (f64, f64) {
    let total = batch * BLOCK_BYTES;
    let buf: Bytes = face
        .alloc(Dtype::U8, total, "swap-speed-bench")
        .await
        .expect("GPU alloc");
    let pieces: Vec<SwapPiece> = (0..batch)
        .map(|i| SwapPiece {
            block: buf.id,
            dev_off: i * BLOCK_BYTES,
            conn_off: 0,
            len: BLOCK_BYTES,
            slot: ConnSlot(i as u64),
        })
        .collect();
    let mut table = SlotTable::new(
        (0..batch)
            .map(|_| HostBlock::zeroed(BLOCK_BYTES))
            .collect::<Vec<_>>(),
    );

    // warmup
    for _ in 0..2 {
        let conn = face
            .swap(SwapDir::Out, &pieces, Box::new(table))
            .await
            .expect("warmup Out");
        table = owl_store::protocol::SlotTable::reclaim(conn).expect("Out 台");
        let conn = face
            .swap(SwapDir::In, &pieces, Box::new(table))
            .await
            .expect("warmup In");
        table = owl_store::protocol::SlotTable::reclaim(conn).expect("In 台");
    }

    let t = Instant::now();
    for _ in 0..iters {
        let conn = face
            .swap(SwapDir::Out, &pieces, Box::new(table))
            .await
            .expect("Out");
        table = owl_store::protocol::SlotTable::reclaim(conn).expect("Out 台");
    }
    let d2h = t.elapsed().as_secs_f64();

    let t = Instant::now();
    for _ in 0..iters {
        let conn = face
            .swap(SwapDir::In, &pieces, Box::new(table))
            .await
            .expect("In");
        table = owl_store::protocol::SlotTable::reclaim(conn).expect("In 台");
    }
    let h2d = t.elapsed().as_secs_f64();

    face.free(&[buf.id]).await.expect("free");
    let bytes = (total * iters) as f64;
    (bytes / d2h / 1e9, bytes / h2d / 1e9)
}

#[ignore]
#[tokio::test(flavor = "current_thread")]
async fn swap_channel_speed() {
    let dev: usize = std::env::var("OWL_SWAP_BENCH_DEV")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(1);
    let mut face = GpuClient::spawn(DeviceSelector::Ordinal(dev)).expect("GpuClient(设备被占?)");
    eprintln!("[swap-speed] device ordinal={dev} block={BLOCK_BYTES}B iters={ITERS}");
    for batch in [1usize, 8, 16, 32, 128] {
        let (d2h, h2d) = run_batch(&mut face, batch, ITERS).await;
        let mb = batch * BLOCK_BYTES / (1024 * 1024);
        eprintln!(
            "[swap-speed] batch={batch:3} ({mb:3} MiB) D2H={d2h:6.2} GB/s  H2D={h2d:6.2} GB/s"
        );
    }
}

/// 200K 上下文：6250 块（32 tok/块），只测一段 D2H/H2D 通道。
#[ignore]
#[tokio::test(flavor = "current_thread")]
async fn swap_200k_context_speed() {
    let dev: usize = std::env::var("OWL_SWAP_BENCH_DEV")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(1);
    let mut face = GpuClient::spawn(DeviceSelector::Ordinal(dev)).expect("GpuClient(设备被占?)");
    let blocks = 200_000usize.div_ceil(32);
    let (d2h, h2d) = run_batch(&mut face, blocks, 3).await;
    eprintln!(
        "[swap-speed] 200k ctx blocks={blocks} ({:.2} GiB) D2H={d2h:.2} GB/s H2D={h2d:.2} GB/s",
        (blocks * BLOCK_BYTES) as f64 / (1u64 << 30) as f64
    );
}

/// 双向并行：Out(D2H) 与 In(H2D) 各自独立缓冲，两个 `swap_begin` 同时飞。
///
/// 注意：真实 swap 同一槽有 A→temp→B 的依赖，不能对同一槽并行；本门只测
/// 两条通道是否能真正重叠，用于判断“跨块流水”是否有收益。
#[ignore]
#[tokio::test(flavor = "current_thread")]
async fn swap_bidir_parallel_speed() {
    let dev: usize = std::env::var("OWL_SWAP_BENCH_DEV")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(1);
    let batch = 16usize;
    let total = batch * BLOCK_BYTES;
    let mut face = GpuClient::spawn(DeviceSelector::Ordinal(dev)).expect("GpuClient");
    let a = face
        .alloc(Dtype::U8, total, "swap-bench-out")
        .await
        .expect("alloc a");
    let b = face
        .alloc(Dtype::U8, total, "swap-bench-in")
        .await
        .expect("alloc b");
    let out: Vec<SwapPiece> = (0..batch)
        .map(|i| SwapPiece {
            block: a.id,
            dev_off: i * BLOCK_BYTES,
            conn_off: 0,
            len: BLOCK_BYTES,
            slot: ConnSlot(i as u64),
        })
        .collect();
    let inn: Vec<SwapPiece> = (0..batch)
        .map(|i| SwapPiece {
            block: b.id,
            dev_off: i * BLOCK_BYTES,
            conn_off: 0,
            len: BLOCK_BYTES,
            slot: ConnSlot(i as u64),
        })
        .collect();
    let mut t_out = SlotTable::new((0..batch).map(|_| HostBlock::zeroed(BLOCK_BYTES)).collect());
    let mut t_in = SlotTable::new((0..batch).map(|_| HostBlock::zeroed(BLOCK_BYTES)).collect());

    let seq = {
        let t = Instant::now();
        for _ in 0..20 {
            t_out = owl_store::protocol::SlotTable::reclaim(
                face.swap(SwapDir::Out, &out, Box::new(t_out))
                    .await
                    .expect("out"),
            )
            .expect("out table");
            t_in = owl_store::protocol::SlotTable::reclaim(
                face.swap(SwapDir::In, &inn, Box::new(t_in))
                    .await
                    .expect("in"),
            )
            .expect("in table");
        }
        t.elapsed().as_secs_f64()
    };

    let par = {
        let t = Instant::now();
        for _ in 0..20 {
            let w1 = face
                .swap_begin(SwapDir::Out, &out, Box::new(t_out))
                .expect("begin out");
            let w2 = face
                .swap_begin(SwapDir::In, &inn, Box::new(t_in))
                .expect("begin in");
            let (r1, r2) = tokio::join!(w1, w2);
            t_out = owl_store::protocol::SlotTable::reclaim(r1.expect("out")).expect("out table");
            t_in = owl_store::protocol::SlotTable::reclaim(r2.expect("in")).expect("in table");
        }
        t.elapsed().as_secs_f64()
    };

    let bytes = (total * 20 * 2) as f64;
    eprintln!(
        "[swap-speed] bidir batch={batch} sequential={:.2} GB/s parallel={:.2} GB/s speedup={:.2}x",
        bytes / seq / 1e9,
        bytes / par / 1e9,
        seq / par
    );
    face.free(&[a.id]).await.expect("free a");
    face.free(&[b.id]).await.expect("free b");
}
