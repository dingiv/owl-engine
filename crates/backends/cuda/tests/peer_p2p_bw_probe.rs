//! **peer_p2p_bw_probe —— 跨卡 P2P 带宽/可用性探针**（2026-12-16）。
//!
//! 为什么：PP（Layer Split）的段间 hand-off 现在是 **host bounce**
//! （`StageLink` = `dtoh_at` + `htod_borrowed`），它的真成本不是 8 MiB，而是
//! `dtoh` 必须**排空 COMPUTE** ⇒ 把首段设备时间（≈70 ms）变成 host 等待点。
//! 要换 D2D，先得回答两件事：
//!
//! 1. 这对卡能不能做 P2P（`peer_alloc` / `peer_import` 成功 + 别名读回数值对）；
//! 2. 跨卡拷贝到底什么速度（如果退化成 host 折返，改 D2D 就是白改）。
//!
//! 判据（本探针只取证，不做断言门）：
//! - 本地同卡 D2D 拷贝带宽（上限参考，`copy_block_at` 本卡两普通块）；
//! - **跨卡读**：B 从「A 的 peer 块」拷贝到自己本地块（源物理在对端显存）；
//! - **跨卡写**：A 自己的块 → 「B 的 peer 块别名」（目的物理在对端显存）。
//!
//! # 运行
//!
//! ```bash
//! CUDA_DEVICE_ORDER=PCI_BUS_ID OWL_PEER_TEST_DEV_A=0 OWL_PEER_TEST_DEV_B=4 \
//!   cargo test --release -p owl-cuda --test peer_p2p_bw_probe -- --nocapture --ignored
//! ```
//! 未设 env = skip（与 `peer_shared_gate` 同风格）。

use owl_cuda::{DeviceClient as _, DeviceSelector, Dtype, GpuClient, GpuServer};

fn assemble(ordinal: usize, tag: &str) -> GpuClient {
    let (tx, rx) = std::sync::mpsc::channel::<owl_cuda::Command>();
    let server = GpuServer::new(rx, DeviceSelector::Ordinal(ordinal), None);
    let client = GpuClient::new(tx);
    std::thread::Builder::new()
        .name(format!("owl-gpu-p2pbw-{tag}"))
        .spawn(move || server.run().expect("server run 异常退出"))
        .expect("起 server 线程失败");
    client
}

fn uuid_of(ordinal: usize) -> String {
    owl_cuda::ffi::device_rows()
        .expect("枚举设备")
        .into_iter()
        .find(|r| r.ordinal == ordinal)
        .map(|r| r.uuid)
        .unwrap_or_else(|| format!("GPU-ord{ordinal}"))
}

/// 单趟拷贝字节数：按 PP 的 chunk 512 载荷量级（4 流 × 512 × 2048 × 2B = 8 MiB）。
const SZ: usize = 8 << 20;
const ROUNDS: usize = 32;

#[tokio::test]
#[ignore = "probe: 跨卡 P2P 带宽（要两张可 P2P 的空闲卡）"]
async fn peer_p2p_bw() {
    let (Some(oa), Some(ob)) = (
        std::env::var("OWL_PEER_TEST_DEV_A")
            .ok()
            .and_then(|v| v.parse().ok()),
        std::env::var("OWL_PEER_TEST_DEV_B")
            .ok()
            .and_then(|v| v.parse().ok()),
    ) else {
        owl_shared::testkit::report::skip(
            "需 OWL_PEER_TEST_DEV_A / OWL_PEER_TEST_DEV_B（两张可 P2P 的空闲卡）",
        );
        return;
    };
    assert_ne!(oa, ob, "A/B 必须是两张不同卡");
    let (ua, ub) = (uuid_of(oa), uuid_of(ob));
    let mut a = assemble(oa, "a");
    let mut b = assemble(ob, "b");

    // 两侧各一块 peer 分配 + 对端导入（对称，和 TP staging 同一套握手）。
    let (own_a, cred_a) = a.peer_alloc(SZ, "bw:a").await.expect("A PeerAlloc");
    let alias_a_on_b = b
        .peer_import(cred_a, SZ, &ua, "bw:alias-a@b")
        .await
        .expect("B 导入 A");
    let (own_b, cred_b) = b.peer_alloc(SZ, "bw:b").await.expect("B PeerAlloc");
    let alias_b_on_a = a
        .peer_import(cred_b, SZ, &ub, "bw:alias-b@a")
        .await
        .expect("A 导入 B");
    a.sync().await.expect("sync a");
    b.sync().await.expect("sync b");
    eprintln!("[p2p-bw] peer 握手 OK: A={ua} ↔ B={ub}，单趟 {SZ} B");

    let gbs = |bytes: usize, secs: f64| bytes as f64 / 1e9 / secs;

    // ── 0) 同卡 D2D 参考（`copy_block_at` 本卡两块）──
    let la = owl_iface::alloc_uninit!(b, Dtype::U32, SZ / 4)
        .await
        .expect("b local src");
    let lb = owl_iface::alloc_uninit!(b, Dtype::U32, SZ / 4)
        .await
        .expect("b local dst");
    // 先种一次，避免页未触达的假快
    b.copy_block_at(&la, 0, &lb, 0, SZ)
        .await
        .expect("warm local");
    b.sync().await.expect("sync warm");
    let t = std::time::Instant::now();
    for _ in 0..ROUNDS {
        b.copy_block_at(&la, 0, &lb, 0, SZ)
            .await
            .expect("local copy");
    }
    b.sync().await.expect("sync local");
    let s = t.elapsed().as_secs_f64();
    eprintln!(
        "[p2p-bw] 同卡 D2D  : {:8.2} ms/趟 = {:6.1} GB/s",
        s * 1e3 / ROUNDS as f64,
        gbs(SZ * ROUNDS, s)
    );

    // ── 1) 跨卡读：B 读 A 的 peer 块（源物理在对端显存）→ B 本地块 ──
    b.copy_block_at(&alias_a_on_b, 0, &lb, 0, SZ)
        .await
        .expect("warm p2p read");
    b.sync().await.expect("sync warm");
    let t = std::time::Instant::now();
    for _ in 0..ROUNDS {
        b.copy_block_at(&alias_a_on_b, 0, &lb, 0, SZ)
            .await
            .expect("p2p read");
    }
    b.sync().await.expect("sync p2p read");
    let s = t.elapsed().as_secs_f64();
    eprintln!(
        "[p2p-bw] 跨卡读 A→B: {:8.2} ms/趟 = {:6.1} GB/s",
        s * 1e3 / ROUNDS as f64,
        gbs(SZ * ROUNDS, s)
    );

    // ── 2) 跨卡写：A 本地块 → B 的 peer 块别名（目的物理在对端显存）──
    let sa = owl_iface::alloc_uninit!(a, Dtype::U32, SZ / 4)
        .await
        .expect("a local src");
    a.copy_block_at(&sa, 0, &alias_b_on_a, 0, SZ)
        .await
        .expect("warm p2p write");
    a.sync().await.expect("sync warm");
    let t = std::time::Instant::now();
    for _ in 0..ROUNDS {
        a.copy_block_at(&sa, 0, &alias_b_on_a, 0, SZ)
            .await
            .expect("p2p write");
    }
    a.sync().await.expect("sync p2p write");
    let s = t.elapsed().as_secs_f64();
    eprintln!(
        "[p2p-bw] 跨卡写 A→B: {:8.2} ms/趟 = {:6.1} GB/s",
        s * 1e3 / ROUNDS as f64,
        gbs(SZ * ROUNDS, s)
    );

    // 收尾：peer 块与普通块各自的释放面不同（普通 Free 对 peer 块 = 响亮 no-op）。
    let _ = (own_a, own_b, alias_a_on_b, alias_b_on_a);
}
