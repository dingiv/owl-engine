//! **跨流依赖律门**（2026-12-18；契约 [`owl_iface::contract::UpStream`] 的律）。
//!
//! # 守的是什么
//!
//! 流内 = CUDA FIFO 保序；**流间 = 并发，零隐式依赖**。历史上
//! `formats/load.rs` 在 H2d 分段上传后立刻在 COMPUTE 流发 i8 量化核 ⇒
//! 尾部分段未落地时核已读 ⇒ **词表尾部（含 `<|im_end|>`）被量化成 0**（`s=1.0`）
//! ⇒ 某些 boot 里模型永远停不下来（写满 max_tokens）。
//!
//! 这类"偶尔坏一次、同 boot 内稳定"的竞态**靠复现抓不住**，所以判据必须钉在
//! **机制**上：server 是否为"读 H2d 写入块"的命令**真的插了事件等待**。
//!
//! # 三条断言
//!
//! | 用例 | 期望 |
//! |---|---|
//! | `H2d` 上传块 → COMPUTE 侧 `copy_block` 读它 | 自动补序次数 **+1**，且拷贝内容 **逐字节等于**上传内容 |
//! | `Compute` 上传块 → COMPUTE 侧 `copy_block` 读它 | 自动补序次数 **不变**（同流 FIFO，零事件） |
//! | 显式 `fence_streams(H2d)` 之后 | 账被清空，后续消费不再补序 |
//!
//! 运行：`OWL_TEST_DEVICE=01:00.0 cargo test -p owl-cuda --test stream_order_gate`
//! （未设 = skip，不隐式选卡）

use owl_cuda::{test_device_ordinal_opt, Command as Envelope, DeviceClient, DeviceSelector, Dtype, GpuClient, GpuServer};
use owl_iface::command::{Command, Outcome};
use owl_iface::contract::UpStream;

/// 手工组装（与 `gpu_server` 同款：管道外部创建，server 跑专职线程）。
fn assemble() -> Option<GpuClient> {
    let ordinal = test_device_ordinal_opt()?;
    let (tx, rx) = std::sync::mpsc::channel::<Envelope>();
    let server = GpuServer::new(rx, DeviceSelector::Ordinal(ordinal), None);
    let client = GpuClient::new(tx);
    std::thread::Builder::new()
        .name("owl-stream-order".into())
        .spawn(move || {
            if let Err(e) = server.run() {
                eprintln!("[stream_order_gate] server 退出(Err): {e}");
            }
        })
        .expect("起 server 线程失败");
    Some(client)
}

async fn alloc(c: &mut GpuClient, elems: usize, name: &str) -> owl_iface::contract::Bytes {
    c.exec(Command::Alloc {
        dtype: Dtype::F32,
        elems,
        zero: true,
        name: name.into(),
    })
    .await
    .expect("exec alloc")
    .into_buf("alloc")
    .expect("alloc 应回 Buf")
}

async fn copy_block(c: &mut GpuClient, src: &owl_iface::contract::Bytes, dst: &owl_iface::contract::Bytes) {
    let n = src.len * src.dtype.size_bytes();
    c.exec(Command::CopyBlock {
        src: src.id,
        src_off_bytes: 0,
        dst: dst.id,
        dst_off_bytes: 0,
        len_bytes: n,
    })
    .await
    .expect("exec copy_block")
    .into_done("copy_block")
    .expect("copy_block 应回 done");
}

async fn read_f32(c: &mut GpuClient, b: &owl_iface::contract::Bytes) -> Vec<f32> {
    let mut bytes = vec![0u8; b.len * b.dtype.size_bytes()];
    c.dtoh(b, &mut bytes).await.expect("dtoh");
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn upload_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// **① H2d 上传 ⇒ 消费方自动补序**（律的兜底面真的生效）。
///
/// 判据双保险：①`stream_order_stats` 的"自动补序"计数必须 +1；
/// ②拷贝结果逐字节等于上传内容（即便补序没生效，也不许靠"这次恰好没坏"过关）。
#[tokio::test]
async fn h2d_upload_then_compute_read_is_ordered() {
    let Some(mut c) = assemble() else {
        eprintln!("OWL_TEST_DEVICE 未设 = skip(不隐式选卡)");
        return;
    };
    // 4 MiB：够大，确保"上传尚未落地"是真实现象（小张量会被 ack 时序掩盖）
    let n = (4 << 20) / 4;
    let src_vals: Vec<f32> = (0..n).map(|i| (i as f32) * 0.5 + 1.0).collect();
    let raw = upload_bytes(&src_vals);

    let dst = alloc(&mut c, n, "gate.h2d.dst").await;
    let out = alloc(&mut c, n, "gate.h2d.out").await;

    let before = c.stream_order_stats().await.expect("stats");
    // 落 **H2d 批量面**：按律，其后的 COMPUTE 消费必须被自动补序
    let mut lease = c
        .alloc_pinned(raw.len(), "gate.h2d.pin")
        .await
        .expect("alloc_pinned");
    lease.slice_bytes_mut().copy_from_slice(&raw);
    c.upload_pinned_on(UpStream::H2d, lease, &dst, 0, raw.len())
        .await
        .expect("upload_pinned_on(H2d)");

    // COMPUTE 侧读它（copy_block 走 COMPUTE；`block_ptr` = 唯一咽喉）
    copy_block(&mut c, &dst, &out).await;
    let after = c.stream_order_stats().await.expect("stats");

    assert!(
        after.1 > before.1,
        "跨流依赖律: H2d 上传后的 COMPUTE 消费**没有被自动补序** \\
         （补序次数 {} → {}；记账块数 {} → {}）",
        before.1,
        after.1,
        before.0,
        after.0
    );
    let got = read_f32(&mut c, &out).await;
    assert_eq!(got.len(), n, "拷贝长度不符");
    assert_eq!(got, src_vals, "跨流补序后内容必须逐字节等于上传内容");
}

/// **② 同流（Compute 面）上传 ⇒ 零事件**（律的第一形态：不许多此一举）。
#[tokio::test]
async fn compute_upload_then_compute_read_needs_no_event() {
    let Some(mut c) = assemble() else {
        eprintln!("OWL_TEST_DEVICE 未设 = skip(不隐式选卡)");
        return;
    };
    let n = (1 << 20) / 4;
    let src_vals: Vec<f32> = (0..n).map(|i| i as f32).collect();
    let raw = upload_bytes(&src_vals);
    let dst = alloc(&mut c, n, "gate.comp.dst").await;
    let out = alloc(&mut c, n, "gate.comp.out").await;

    let before = c.stream_order_stats().await.expect("stats");
    let mut lease = c
        .alloc_pinned(raw.len(), "gate.comp.pin")
        .await
        .expect("alloc_pinned");
    lease.slice_bytes_mut().copy_from_slice(&raw);
    c.upload_pinned_on(UpStream::Compute, lease, &dst, 0, raw.len())
        .await
        .expect("upload_pinned_on(Compute)");
    copy_block(&mut c, &dst, &out).await;
    let after = c.stream_order_stats().await.expect("stats");

    assert_eq!(
        after.0, before.0,
        "同流（Compute）上传不得进 H2d 记账（记账块数 {} → {}）",
        before.0, after.0
    );
    assert_eq!(
        after.1, before.1,
        "同流（Compute）上传不得触发跨流补序（{} → {}）",
        before.1, after.1
    );
    assert_eq!(read_f32(&mut c, &out).await, src_vals, "同流拷贝内容必须正确");
}

/// **④ 命名律的显式对**：`h2d_sync`（= 主流/COMPUTE）不补序；
/// `h2d_async`（= H2d 批量面）必补序。两个名字就是"要不要建序"的告示。
#[tokio::test]
async fn named_h2d_pair_encodes_the_ordering_obligation() {
    let Some(mut c) = assemble() else {
        eprintln!("OWL_TEST_DEVICE 未设 = skip(不隐式选卡)");
        return;
    };
    let n = 4096usize;
    let src_vals: Vec<f32> = (0..n).map(|i| (i as f32) + 0.25).collect();
    let raw = upload_bytes(&src_vals);

    // h2d_sync（主流）：上传与消费同流 ⇒ 不触发补序
    let dst = alloc(&mut c, n, "gate.pair.dst").await;
    let out = alloc(&mut c, n, "gate.pair.out").await;
    let before = c.stream_order_stats().await.expect("stats");
    let mut lease = c.alloc_pinned(raw.len(), "gate.pair.pin").await.expect("pin");
    lease.slice_bytes_mut().copy_from_slice(&raw);
    c.h2d_sync(lease, &dst, 0, raw.len()).await.expect("h2d_sync");
    copy_block(&mut c, &dst, &out).await;
    let after = c.stream_order_stats().await.expect("stats");
    assert_eq!(after.1, before.1, "h2d_sync 走 COMPUTE ⇒ 不得触发跨流补序");
    assert_eq!(read_f32(&mut c, &out).await, src_vals, "h2d_sync 内容必须正确");

    // h2d_async（H2d 批量面）：消费方必须被自动补序
    let dst2 = alloc(&mut c, n, "gate.pair2.dst").await;
    let out2 = alloc(&mut c, n, "gate.pair2.out").await;
    let before2 = c.stream_order_stats().await.expect("stats");
    let mut lease2 = c.alloc_pinned(raw.len(), "gate.pair2.pin").await.expect("pin");
    lease2.slice_bytes_mut().copy_from_slice(&raw);
    c.h2d_async(lease2, &dst2, 0, raw.len()).await.expect("h2d_async");
    copy_block(&mut c, &dst2, &out2).await;
    let after2 = c.stream_order_stats().await.expect("stats");
    assert!(
        after2.1 > before2.1,
        "h2d_async 走 H2d 批量面 ⇒ 首次消费必须自动补序（{} → {}）",
        before2.1,
        after2.1
    );
    assert_eq!(read_f32(&mut c, &out2).await, src_vals, "h2d_async 内容必须正确");
}

/// **③ 显式 `fence_streams(H2d)` 之后账被清空**（栅栏口真的落地）。
#[tokio::test]
async fn fence_streams_clears_the_h2d_ledger() {
    let Some(mut c) = assemble() else {
        eprintln!("OWL_TEST_DEVICE 未设 = skip(不隐式选卡)");
        return;
    };
    let n = 1024usize;
    let raw = upload_bytes(&vec![7.0f32; n]);
    let dst = alloc(&mut c, n, "gate.fence.dst").await;

    let mut lease = c
        .alloc_pinned(raw.len(), "gate.fence.pin")
        .await
        .expect("alloc_pinned");
    lease.slice_bytes_mut().copy_from_slice(&raw);
    c.upload_pinned_on(UpStream::H2d, lease, &dst, 0, raw.len())
        .await
        .expect("upload");
    let marked = c.stream_order_stats().await.expect("stats").0;

    c.fence_streams(UpStream::H2d).await.expect("fence_streams");
    // 栅栏后：账已清 ⇒ 再消费**不应**再补序
    let before = c.stream_order_stats().await.expect("stats");
    let out = alloc(&mut c, n, "gate.fence.out").await;
    copy_block(&mut c, &dst, &out).await;
    let after = c.stream_order_stats().await.expect("stats");

    assert!(marked > 0, "H2d 上传必须记账（`h2d_marks` 是**累计**计数）");
    assert_eq!(
        after.1, before.1,
        "fence_streams(H2d) 之后账必须清空 ⇒ 后续消费不得再补序（{} → {}）",
        before.1, after.1
    );
    assert_eq!(read_f32(&mut c, &out).await, vec![7.0f32; n]);
}
