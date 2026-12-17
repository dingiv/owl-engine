//! **peer_handoff_bench —— PP 段间 hand-off 的三条路径对比**（2026-12-16 M4-D2D）。
//!
//! 背景（施工单 §M4 / 本会话实测）：
//! - 现役 hand-off = **host bounce**（`StageLink` = `dtoh_at` + `htod_borrowed`）。
//!   它真正的成本不是 8 MiB，而是 **dtoh 必须排空 COMPUTE** ⇒ 首段设备时间
//!   （≈70 ms/chunk）变成 host 的等待点（两级乒乓把等待从 73 ms 压到 16 ms，
//!   但天花板仍是 host）。
//! - 换 P2P 的前提（本台子逐条量）：①跨卡**读**通不通、多快；②跨卡**写**是否可用
//!   （本机驱动：`CUDA_ERROR_INVALID_VALUE` —— 见 `peer_p2p_bw_probe`）；③**核**从
//!   对端显存读（BAR1 别名）的带宽；④ready/release 游标协议（`owl_ho_*`）能不能
//!   在不占用 host 的前提下把次序钉住。
//!
//! 三条路径（各 8 趟，8 MiB/趟 = chunk 512 的 4 条 HC 流）：
//! 1. `host`  : A `dtoh_at` → B `htod_borrowed`（现役语义；每趟都排空 COMPUTE）；
//! 2. `p2p`   : A 抄进自己的 peer 槽 + `publish` → B `wait` + 抄回本地（**host 不碰字节**）；
//! 3. `kread` : B 的**核**直接从 A 的 peer 槽读（零拷贝档的带宽上限）。
//!
//! 跑法：
//! ```bash
//! CUDA_DEVICE_ORDER=PCI_BUS_ID OWL_PEER_TEST_DEV_A=0 OWL_PEER_TEST_DEV_B=4 \
//!   cargo test --release -p owl-kernels --features device --test peer_handoff_bench -- --nocapture
//! ```

use owl_cuda::{DeviceClient as _, DeviceSelector, Dtype, GpuClient, GpuServer};
use owl_macros::owl_test;
use std::time::Instant;

const SZ: usize = 8 << 20;
const ROUNDS: usize = 8;
const TIMEOUT_NS: u64 = 5_000_000_000;

fn assemble(ordinal: usize, tag: &str) -> GpuClient {
    let (tx, rx) = std::sync::mpsc::channel::<owl_cuda::Command>();
    let server = GpuServer::new(rx, DeviceSelector::Ordinal(ordinal), None);
    let client = GpuClient::new(tx);
    std::thread::Builder::new()
        .name(format!("owl-ho-{tag}"))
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

fn dev(name: &str) -> Option<usize> {
    std::env::var(name).ok()?.parse().ok()
}

/// 造一份可校验的 f16 载荷（值域小：f16 精确）
fn payload(n_half: usize) -> Vec<u8> {
    let mut s: u64 = 0x9e3779b97f4a7c15;
    let mut v = Vec::with_capacity(n_half * 2);
    for _ in 0..n_half {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let x = half::f16::from_f32(((s >> 40) & 0xff) as f32 / 32.0);
        v.extend_from_slice(&x.to_le_bytes());
    }
    v
}

#[owl_test(gpu)]
async fn peer_handoff_bench() {
    let (Some(oa), Some(ob)) = (dev("OWL_PEER_TEST_DEV_A"), dev("OWL_PEER_TEST_DEV_B")) else {
        owl_shared::testkit::report::skip(
            "需 OWL_PEER_TEST_DEV_A / OWL_PEER_TEST_DEV_B（两张可 P2P 的空闲卡）",
        );
        return;
    };
    assert_ne!(oa, ob, "A/B 必须是两张不同卡");
    let (ua, ub) = (uuid_of(oa), uuid_of(ob));
    let mut a = assemble(oa, "a");
    let mut b = assemble(ob, "b");
    let gbs = |bytes: usize, secs: f64| bytes as f64 / 1e9 / secs;

    // ── 设备块：A 的载荷源 / 两侧各自的落地块 / A 的 peer 槽 + 游标 ──
    let n_half = SZ / 2;
    let host = payload(n_half);
    let src_a = owl_iface::htod!(
        a,
        Dtype::F16,
        &owl_kernels::contract::Shape::from(vec![n_half]),
        &host
    )
    .await
    .expect("A htod 源")
    .view(Dtype::F16, 1);
    let dst_b = owl_iface::alloc_uninit!(b, Dtype::F16, SZ / 2)
        .await
        .expect("B 落地块")
        .view(Dtype::F16, 1);
    let dst_a = owl_iface::alloc_uninit!(a, Dtype::F16, SZ / 2)
        .await
        .expect("A 落地块")
        .view(Dtype::F16, 1);

    // peer 槽（A 所有）+ 游标/err（A 所有）；B 各导入一份别名。
    let (slot_a, cred_slot) = a.peer_alloc(SZ, "ho:slot").await.expect("slot PeerAlloc");
    let slot_a = slot_a.view(Dtype::F16, 1);
    let slot_on_b = b
        .peer_import(cred_slot, SZ, &ua, "ho:slot@b")
        .await
        .expect("B 导入 slot")
        .view(Dtype::F16, 1);
    let (flags_a, cred_flags) = a
        .peer_alloc(4096, "ho:flags")
        .await
        .expect("flags PeerAlloc");
    let flags_a = flags_a.view(Dtype::U32, 1);
    let flags_on_b = b
        .peer_import(cred_flags, 4096, &ua, "ho:flags@b")
        .await
        .expect("B 导入 flags")
        .view(Dtype::U32, 1);
    // **跨卡写被驱动拒**（本机实测）⇒ release 游标住在 **B** 侧，A 只读它。
    let (rel_b, cred_rel) = b.peer_alloc(4096, "ho:rel").await.expect("rel PeerAlloc");
    let rel_b = rel_b.view(Dtype::U32, 1);
    let rel_on_a = a
        .peer_import(cred_rel, 4096, &ub, "ho:rel@a")
        .await
        .expect("A 导入 rel")
        .view(Dtype::U32, 1);
    let (err_a, cred_err) = a.peer_alloc(4096, "ho:err").await.expect("err PeerAlloc");
    let err_a = err_a.view(Dtype::U32, 1);
    let err_on_b = b
        .peer_import(cred_err, 4096, &ua, "ho:err@b")
        .await
        .expect("B 导入 err")
        .view(Dtype::U32, 1);
    // 游标块清零（seq 从 1 起 ⇒ 初始 0 表示"从未写过"）
    let zero = owl_iface::alloc_uninit!(a, Dtype::U32, 8)
        .await
        .expect("zero");
    let zero = zero.view(Dtype::U32, 1);
    a.copy_block_at(&zero, 0, &flags_a, 0, 32)
        .await
        .expect("清游标");
    a.sync().await.expect("sync");
    eprintln!("[ho] 握手 OK: A={ua} ↔ B={ub}");

    // ── 路径 1：host bounce（现役语义；每趟 dtoh 排空 COMPUTE）──
    let mut buf = vec![0u8; SZ];
    let t = Instant::now();
    for _ in 0..ROUNDS {
        a.dtoh_at(&src_a, 0, &mut buf).await.expect("dtoh");
        b.htod_borrowed(&dst_b, 0, &buf).await.expect("htod");
    }
    b.sync().await.expect("sync b");
    let s = t.elapsed().as_secs_f64();
    eprintln!(
        "[ho] host bounce : {:7.2} ms/趟 = {:5.1} GB/s",
        s * 1e3 / ROUNDS as f64,
        gbs(SZ * ROUNDS, s)
    );

    // ── 诊断 C（HO_DIAG_WAIT）：A 先 publish，B 再 wait（验"核读对端别名"）──
    if std::env::var("HO_DIAG_WAIT").is_ok() {
        a.launch(owl_kernels::client::handoff::publish_msg(&flags_a, 0, 3).expect("publish"))
            .await
            .expect("A publish");
        a.sync().await.expect("sync publish");
        b.launch(
            owl_kernels::client::handoff::wait_msg(&flags_on_b, 0, 3, &err_on_b, 2_000_000_000)
                .expect("wait"),
        )
        .await
        .expect("B wait 单发");
        b.sync().await.expect("sync B wait");
        let mut v = [0u8; 4];
        b.dtoh_at(&err_on_b, 0, &mut v).await.expect("读 err");
        eprintln!(
            "[ho] 诊断C: B wait 返回，err={} （0 = 等到）",
            u32::from_le_bytes(v)
        );
        return;
    }
    // ── 诊断 B（HO_DIAG_KERNEL）：只发射 publish 一核，验 ABI ──
    if std::env::var("HO_DIAG_KERNEL").is_ok() {
        a.launch(owl_kernels::client::handoff::publish_msg(&flags_a, 0, 7).expect("publish"))
            .await
            .expect("A publish 单发");
        a.sync().await.expect("sync publish");
        let mut v = [0u8; 4];
        a.dtoh_at(&flags_a, 0, &mut v).await.expect("读 flags");
        eprintln!(
            "[ho] 诊断B: publish 后 flags[0] = {}",
            u32::from_le_bytes(v)
        );
        return;
    }
    // ── 诊断 A（HO_DIAG_COPY）：只测两条 copy，不碰游标核 ──
    if std::env::var("HO_DIAG_COPY").is_ok() {
        a.copy_block_at(&src_a, 0, &slot_a, 0, SZ)
            .await
            .expect("A 抄槽");
        a.sync().await.expect("sync A copy");
        eprintln!("[ho] 诊断A: A→own peer 槽 OK");
        b.copy_block_at(&slot_on_b, 0, &dst_b, 0, SZ)
            .await
            .expect("B 拉回");
        b.sync().await.expect("sync B copy");
        eprintln!("[ho] 诊断A: 别名→B 本地 OK");
        let mut got = vec![0u8; SZ];
        b.dtoh_at(&dst_b, 0, &mut got).await.expect("读回 B");
        assert_eq!(got, host, "诊断A: 内容不一致");
        eprintln!("[ho] 诊断A: 内容逐字节一致 ⇒ 两条 copy 都好");
        return;
    }
    // ── 路径 2：P2P（A 抄进 peer 槽 + publish；B wait + 抄回）—— host 不碰字节 ──
    let t = Instant::now();
    for i in 0..ROUNDS {
        let seq = (i as u32) + 1;
        // A：本卡 D2D 抄进自己的 peer 槽（305 GB/s 档），然后发布 ready
        a.copy_block_at(&src_a, 0, &slot_a, 0, SZ)
            .await
            .expect("A 抄槽");
        a.launch(owl_kernels::client::handoff::publish_msg(&flags_a, 0, seq).expect("publish"))
            .await
            .expect("A publish");
        // B：等 ready → 拉回本地（跨卡读 6.7 GB/s 档）
        b.launch(
            owl_kernels::client::handoff::wait_msg(&flags_on_b, 0, seq, &err_on_b, TIMEOUT_NS)
                .expect("wait"),
        )
        .await
        .expect("B wait");
        b.copy_block_at(&slot_on_b, 0, &dst_b, 0, SZ)
            .await
            .expect("B 拉回");
        // 消费端 release（生产里由 stage1 之后发；这里紧跟拉回）
        b.launch(owl_kernels::client::handoff::publish_msg(&rel_b, 0, seq).expect("release"))
            .await
            .expect("B release");
        // A：下一轮覆盖前等这一轮的 release（稳态下应为 0 等待）
        if i + 1 < ROUNDS {
            a.launch(
                owl_kernels::client::handoff::wait_msg(&rel_on_a, 0, seq, &err_a, TIMEOUT_NS)
                    .expect("wait rel"),
            )
            .await
            .expect("A wait release");
        }
    }
    a.sync().await.expect("sync final");
    b.sync().await.expect("sync final");
    let s = t.elapsed().as_secs_f64();
    eprintln!(
        "[ho] p2p（publish/wait）: {:7.2} ms/趟 = {:5.1} GB/s（含等待，稳态应≈copy 时间）",
        s * 1e3 / ROUNDS as f64,
        gbs(SZ * ROUNDS, s)
    );
    // err 必须仍是 0（超时会被置 1）
    let mut errv = [0u8; 4];
    b.dtoh_at(&err_on_b, 0, &mut errv).await.expect("读 err");
    assert_eq!(
        u32::from_le_bytes(errv),
        0,
        "游标等待超时了（err=1）—— 协议或带宽有问题"
    );

    // 数值校验：B 拉到的东西必须逐字节等于 A 的源
    let mut got = vec![0u8; SZ];
    b.dtoh_at(&dst_b, 0, &mut got).await.expect("读回 B");
    assert_eq!(got, host, "P2P 拉回内容与源不一致");

    // ── 路径 3：核直接从对端显存读（零拷贝档的上限）──
    let out = owl_iface::alloc_uninit!(b, Dtype::F32, 8)
        .await
        .expect("kread out");
    for grid in [128u32, 512, 1024] {
        let t = Instant::now();
        for _ in 0..ROUNDS {
            b.launch(owl_kernels::client::handoff::bench_read_msg(
                &slot_on_b, &out, n_half, grid,
            ))
            .await
            .expect("kread");
        }
        b.sync().await.expect("sync kread");
        let s = t.elapsed().as_secs_f64();
        eprintln!(
            "[ho] 核读对端(grid={grid}): {:7.2} ms/趟 = {:5.1} GB/s",
            s * 1e3 / ROUNDS as f64,
            gbs(SZ * ROUNDS, s)
        );
    }
    let mut ksum = [0u8; 4];
    b.dtoh_at(&out, 0, &mut ksum).await.expect("读 ksum");
    eprintln!(
        "[ho] 核读校验和 = {}（非 0 = 真读到了数据）",
        f32::from_le_bytes(ksum)
    );

    let _ = (dst_a,);
}
