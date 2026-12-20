//! **非阻塞 free/copy 生命周期门**（2026-12-19）。
//!
//! 验三件：
//! 1. `copy_batch_queued` 不等待回执，但紧随的 COMPUTE 核仍读到正确的拷贝；
//! 2. `free_queued` 在长 GPU 队列中先入队 Free，后续同流 alloc/write/launch
//!    复用时，旧队列里的读者不被覆写、新读者读到新值；
//! 3. 两条 queued 口的 server 错误都由**两代** `settle_pending_writes` 响亮上抛；
//!    `DeviceHandle::free_queued` 转发同一语义。
//!
//! 运行：`OWL_TEST_DEVICE=01:00.0 cargo test --release -p owl-cuda \
//!        --test queued_lifetime_gate -- --nocapture --test-threads=1`

use owl_cuda::{
    test_device_ordinal_opt, DeviceClient as _, DeviceSelector, Dtype, GpuClient, GpuServer, Shape,
};
use owl_iface::contract::{Arg, Bytes, KernelSource, LaunchMsg, UpStream};

fn assemble(dev: usize, tag: &str) -> (GpuClient, std::thread::JoinHandle<()>) {
    let (tx, rx) = std::sync::mpsc::channel::<owl_cuda::Command>();
    let server = GpuServer::new(rx, DeviceSelector::Ordinal(dev), None);
    let client = GpuClient::new(tx);
    let join = std::thread::Builder::new()
        .name(format!("owl-queued-life-{tag}"))
        .spawn(move || {
            if let Err(e) = server.run() {
                eprintln!("[queued-life] server 退出(Err): {e}");
            }
        })
        .expect("起 server 线程");
    (client, join)
}

fn le_f32(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn de_f32(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

const ADD_KERNEL: &str = "owl_add_f32";

fn add_msg(a: &Bytes, b: &Bytes, out: &Bytes, n: usize) -> LaunchMsg {
    LaunchMsg {
        kernel: KernelSource {
            name: ADD_KERNEL.into(),
            source: owl_kernels::ops::source(ADD_KERNEL).to_string(),
        },
        args: vec![
            Arg::block(a.id, a.dtype, a.rank),
            Arg::block(b.id, b.dtype, b.rank),
            Arg::block(out.id, out.dtype, out.rank),
            Arg::U64(n as u64),
        ],
        grid: ((n as u32).div_ceil(256), 1, 1),
        block: (256, 1, 1),
        shared_mem: 0,
        out_elems: n,
    }
}

async fn settle_twice(c: &mut GpuClient) -> Result<(), owl_iface::contract::ModelError> {
    c.settle_pending_writes().await?;
    c.settle_pending_writes().await
}

async fn alloc_htod(c: &mut GpuClient, vals: &[f32], name: &str) -> Bytes {
    // 主流（COMPUTE）写，测试 setup 不引入 H2d 跨流序。
    c.htod_sync(
        Dtype::F32,
        &Shape::from(vec![vals.len()]),
        &le_f32(vals),
        name,
    )
    .await
    .expect("htod")
    .view(Dtype::F32, 1)
}

async fn alloc_uninit(c: &mut GpuClient, n: usize, name: &str) -> Bytes {
    c.alloc_uninit(Dtype::F32, n, name)
        .await
        .expect("alloc_uninit")
        .view(Dtype::F32, 1)
}

async fn read_f32(c: &mut GpuClient, b: &Bytes, n: usize) -> Vec<f32> {
    c.sync().await.expect("sync");
    let mut buf = vec![0u8; n * 4];
    c.dtoh(b, &mut buf).await.expect("dtoh");
    de_f32(&buf)
}

/// ① `copy_batch_queued` 后立刻在同一 COMPUTE 流消费，值必须正确。
#[tokio::test]
async fn copy_batch_queued_is_ordered_before_consumer() {
    let Some(dev) = test_device_ordinal_opt() else {
        return;
    };
    let (mut c, srv) = assemble(dev, "copy");
    const N: usize = 4096;
    let src_vals: Vec<f32> = (0..N).map(|i| (i as f32) * 0.25 - 3.0).collect();
    let src = alloc_htod(&mut c, &src_vals, "q.src").await;
    let mid = alloc_uninit(&mut c, N, "q.mid").await;
    let out = alloc_uninit(&mut c, N, "q.out").await;
    c.copy_batch_queued(&[(src.clone(), 0, mid.clone(), 0, N * 4)])
        .await
        .expect("copy_batch_queued");
    // 不 sync、不 settle，立即发消费核（同 COMPUTE 流 FIFO）。
    c.launch(add_msg(&mid, &mid, &out, N))
        .await
        .expect("consumer launch");
    let got = read_f32(&mut c, &out, N).await;
    for (i, &g) in got.iter().enumerate() {
        assert!(
            (g - 2.0 * src_vals[i]).abs() < 1e-4,
            "copy_batch_queued 后消费核读到旧值/半成品: i={i} got={g} want={}",
            2.0 * src_vals[i]
        );
    }
    settle_twice(&mut c).await.expect("settle queued copy");
    c.close().await.expect("close");
    drop(c);
    srv.join().expect("server thread join");
    eprintln!("[queued-life] copy_batch_queued 同流保序 ✓");
}

/// ② 长 GPU 队列 + `free_queued` 复用：旧读者仍读旧内容，新读者读新内容。
///
/// 构造：先排 96 发读 `a` 的加法核（最坏 96×N 工作），随后 `free_queued(a)`，
/// 立刻同尺寸 alloc/write 新值 `b` 并发读 `b` 的核。若 Free/alloc 跨流错序，
/// 新写会提前覆盖 `a`，前 96 发里部分输出会变成 2+9=11 而不是 2。这里只查
/// 最终 out（最后一发读到 a 的结果）：把 `a` 放在链末仍必须为 2。
#[tokio::test]
async fn free_queued_then_realloc_keeps_old_reader_isolated() {
    let Some(dev) = test_device_ordinal_opt() else {
        return;
    };
    let (mut c, srv) = assemble(dev, "free");
    const N: usize = 8 << 20; // 32 MiB/块：96 发读 A = 约 24GB 级工作，足够覆盖 host 后续提交
    let a = alloc_htod(&mut c, &vec![1.0f32; N], "q.a").await;
    let one = alloc_htod(&mut c, &vec![1.0f32; N], "q.one").await;
    let out = alloc_uninit(&mut c, N, "q.out").await;
    for _ in 0..96 {
        c.launch(add_msg(&a, &one, &out, N))
            .await
            .expect("long reader launch");
    }
    c.free_queued(&[a.id]).await.expect("free_queued(a)");
    // 同尺寸重新分配并异流写（Compute）——若内存池复用 a 的地址，写必须排在
    // 前面 96 发读者之后；否则 out 会被 2+9=11 污染。
    let b = alloc_uninit(&mut c, N, "q.b").await;
    c.write_bytes_on(UpStream::Compute, &b, 0, le_f32(&vec![9.0f32; N]))
        .await
        .expect("write b queued");
    let out2 = alloc_uninit(&mut c, N, "q.out2").await;
    c.launch(add_msg(&b, &one, &out2, N))
        .await
        .expect("new reader launch");
    let got = read_f32(&mut c, &out, N).await;
    let bad = got.iter().filter(|&&x| (x - 2.0).abs() > 1e-4).count();
    assert_eq!(bad, 0, "旧读者被复用写污染：{bad} 个值≠2.0（样例 {:?}）", &got[..8]);
    let got2 = read_f32(&mut c, &out2, N).await;
    let bad2 = got2.iter().filter(|&&x| (x - 10.0).abs() > 1e-4).count();
    assert_eq!(bad2, 0, "新读者未读到新值 10.0：{bad2} 个不符（样例 {:?}）", &got2[..8]);
    settle_twice(&mut c).await.expect("settle free_queued/write");
    c.close().await.expect("close");
    drop(c);
    srv.join().expect("server thread join");
    eprintln!("[queued-life] free_queued 长队列复用隔离 ✓");
}

/// ③ 错误延迟上抛：queued 口发命令时 Ok，必须由两代 settle 收出 Err。
#[tokio::test]
async fn queued_errors_surface_on_second_settle() {
    let Some(dev) = test_device_ordinal_opt() else {
        return;
    };
    let (mut c, srv) = assemble(dev, "err");
    // 未命名/未知 id：server free_blocks 拒绝；queued 口此刻不能返回 Err（还没等回执）。
    c.free_queued(&[0xDEAD_BEEF]).await.expect(
        "free_queued 只入队；server 错误应挂 pending_writes，不得在此同步返回",
    );
    c.settle_pending_writes()
        .await
        .expect("第一代 settle 只收上一代（本次刚挂的留在 pending）");
    let e = c
        .settle_pending_writes()
        .await
        .expect_err("第二代 settle 必须把 free 的未知块错误上抛");
    let msg = format!("{e}");
    assert!(
        msg.contains("free") || msg.contains("块") || msg.contains("账本"),
        "错误消息须定位 free 块: {msg}"
    );
    eprintln!("[queued-life] free_queued 错误第二代 settle 上抛 ✓: {msg}");

    // copy_batch_queued 越界错误同样两代上抛。
    const N: usize = 64;
    let src = alloc_htod(&mut c, &vec![1.0f32; N], "q.csrc").await;
    let dst = alloc_uninit(&mut c, N, "q.cdst").await;
    c.copy_batch_queued(&[(src.clone(), 0, dst.clone(), 4, N * 4)])
        .await
        .expect("copy_batch_queued 只入队（越界由 server 拒绝）");
    c.settle_pending_writes().await.expect("第一代 settle");
    let e2 = c
        .settle_pending_writes()
        .await
        .expect_err("第二代 settle 必须把 copy 越界上抛");
    let msg2 = format!("{e2}");
    assert!(
        msg2.contains("copy") || msg2.contains("越界") || msg2.contains("dst"),
        "错误消息须定位 copy 越界: {msg2}"
    );
    eprintln!("[queued-life] copy_batch_queued 错误第二代 settle 上抛 ✓: {msg2}");

    // 清理有效块（普通 free；之前越界 copy 并未改账/删块）并确认服务仍正常。
    c.sync().await.expect("sync after errors");
    c.free(&[src.id, dst.id]).await.expect("cleanup free");
    let probe = alloc_htod(&mut c, &[7.0f32; 4], "q.probe").await;
    let got = read_f32(&mut c, &probe, 4).await;
    assert!(got.iter().all(|&x| x == 7.0), "错误回执后服务仍应可用: {got:?}");
    c.free(&[probe.id]).await.expect("cleanup probe");
    c.close().await.expect("close");
    drop(c);
    srv.join().expect("server thread join");
}

/// ④ `DeviceHandle::free_queued` 显式转发（引擎实际走这层）。
#[tokio::test]
async fn device_handle_free_queued_forwards_and_errors_surface() {
    let Some(dev) = test_device_ordinal_opt() else {
        return;
    };
    let (c, srv) = assemble(dev, "handle");
    let mut h = owl_iface::handle::DeviceHandle::new(c, None);
    let b = h
        .alloc(Dtype::F32, 128, "q.h")
        .await
        .expect("handle alloc");
    h.free_queued(&[b.id]).await.expect("handle free_queued ok");
    h.settle_pending_writes().await.expect("handle settle 1");
    h.settle_pending_writes().await.expect("handle settle 2");
    // 未知 id 经 handle（无 store ledger 时 validate 放行）由 server 延迟拒绝。
    h.free_queued(&[0xDEAD_BEEF]).await.expect("handle queued unknown");
    h.settle_pending_writes().await.expect("handle settle err 1");
    let e = h
        .settle_pending_writes()
        .await
        .expect_err("handle 的第二代 settle 必须上抛 server free 错误");
    h.client_mut().close().await.expect("close");
    drop(h);
    srv.join().expect("server thread join");
    eprintln!("[queued-life] DeviceHandle::free_queued 转发 + 延迟错误 ✓: {e}");
}
