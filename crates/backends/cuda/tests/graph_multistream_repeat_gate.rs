//! **graph_multistream_repeat_gate —— 同一张图里"反复 fork/join"的门**。
//!
//! 背景（2026-12-11）：shared expert 双流第一次接线时，40 层里每层都
//! `Route(AUX) → shared → Route(COMPUTE) → routed → Join`，短 canary 输出
//! `!!!!`。单层 M1 门是绿的，所以缺的判据在**第二次 fork**：
//! `capture_route_to` 只对"首次卷入"的流建 fork 边；`capture_join` 之后
//! 若不把该流从 `involved` 摘掉，下一层就不会再建 fork 边 ⇒ AUX 的第二段
//! 工作不依赖主链的新输入（读到旧值/未初始化值）。
//!
//! 本门用两个连续的同形段把这条判据钉死：
//!
//! ```text
//! COMPUTE: h1 = h0 + 1
//! Route(AUX)
//!   AUX:   s0 = h1 + 3          ← 必须等 h1
//! Route(COMPUTE)
//! COMPUTE: o0 = h1 + s0
//! Join                          ← COMPUTE 等 AUX
//! COMPUTE: h2 = o0 + 1
//! Route(AUX)
//!   AUX:   s1 = h2 + 3          ← 第二次 fork：必须等 h2
//! Route(COMPUTE)
//! COMPUTE: o1 = h2 + s1
//! Join
//! ```
//!
//! 判据：
//! - 数值：`o0=7`、`h2=8`、`o1=19`；
//! - 结构：`graph.forks == 2`、`graph.joins == 2`
//!   （只建一次 fork ⇒ 第二次的 AUX 读不到 h2 / 图形账本只有 1 条 fork）。
//!
//! # 运行
//!
//! ```bash
//! OWL_GRAPH_MEMCPY_DEV=1 cargo test -p owl-cuda --features arch-sm86 \
//!   --test graph_multistream_repeat_gate -- --nocapture --test-threads=1
//! ```

use owl_cuda::{
    DeviceClient as _, DeviceSelector, Dtype, GpuClient, GpuServer, Shape, STREAM_COMPUTE_AUX,
};
use owl_iface::contract::{Arg, Bytes, KernelSource, LaunchMsg};

fn assemble(ordinal: usize, tag: &str) -> GpuClient {
    let (tx, rx) = std::sync::mpsc::channel::<owl_cuda::Command>();
    let server = GpuServer::new(rx, DeviceSelector::Ordinal(ordinal), None);
    let client = GpuClient::new(tx);
    std::thread::Builder::new()
        .name(format!("owl-gpu-repeat-{tag}"))
        .spawn(move || server.run().expect("server run 异常退出"))
        .expect("起 server 线程失败");
    client
}

fn dev() -> usize {
    std::env::var("OWL_GRAPH_MEMCPY_DEV")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or_else(owl_cuda::test_device_ordinal)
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

async fn read_f32(c: &mut GpuClient, blk: &Bytes, n: usize) -> Vec<f32> {
    c.sync().await.expect("sync(取数前)");
    let mut buf = vec![0u8; n * 4];
    c.dtoh(blk, &mut buf).await.expect("dtoh");
    de_f32(&buf)
}

fn counter(tag: &str) -> u64 {
    owl_shared::metrics::query_metrics(&owl_shared::metrics::MetricsFilter::new().tag(tag))
        .iter()
        .map(|x| x.counter)
        .sum()
}

#[tokio::test]
async fn repeated_fork_join_has_one_fork_per_segment() {
    let d = dev();
    let _ = owl_shared::metrics::init_metrics(owl_shared::metrics::MetricsStore::new());
    let mut c = assemble(d, "repeat");
    const N: usize = 256;

    let h0 = owl_iface::htod!(
        c,
        Dtype::F32,
        &Shape::from(vec![N]),
        &le_f32(&vec![1.0f32; N])
    )
    .await
    .expect("htod h0")
    .view(Dtype::F32, 1);
    let one = owl_iface::htod!(
        c,
        Dtype::F32,
        &Shape::from(vec![N]),
        &le_f32(&vec![1.0f32; N])
    )
    .await
    .expect("htod one")
    .view(Dtype::F32, 1);
    let three = owl_iface::htod!(
        c,
        Dtype::F32,
        &Shape::from(vec![N]),
        &le_f32(&vec![3.0f32; N])
    )
    .await
    .expect("htod three")
    .view(Dtype::F32, 1);

    let h1 = owl_iface::alloc_uninit!(c, Dtype::F32, N)
        .await
        .expect("h1")
        .view(Dtype::F32, 1);
    let h2 = owl_iface::alloc_uninit!(c, Dtype::F32, N)
        .await
        .expect("h2")
        .view(Dtype::F32, 1);
    let s0 = owl_iface::alloc_uninit!(c, Dtype::F32, N)
        .await
        .expect("s0")
        .view(Dtype::F32, 1);
    let s1 = owl_iface::alloc_uninit!(c, Dtype::F32, N)
        .await
        .expect("s1")
        .view(Dtype::F32, 1);
    let o0 = owl_iface::alloc_uninit!(c, Dtype::F32, N)
        .await
        .expect("o0")
        .view(Dtype::F32, 1);
    let o1 = owl_iface::alloc_uninit!(c, Dtype::F32, N)
        .await
        .expect("o1")
        .view(Dtype::F32, 1);
    let r0 = owl_iface::alloc_uninit!(c, Dtype::F32, N)
        .await
        .expect("r0")
        .view(Dtype::F32, 1);
    let r1 = owl_iface::alloc_uninit!(c, Dtype::F32, N)
        .await
        .expect("r1")
        .view(Dtype::F32, 1);
    c.sync().await.expect("sync setup");

    let before_fork = counter("graph.forks");
    let before_join = counter("graph.joins");
    c.graph_begin().await.expect("graph_begin");

    // 第 1 段
    c.launch(add_msg(&h0, &one, &h1, N))
        .await
        .expect("h1 = h0 + 1");
    c.capture_route_to(STREAM_COMPUTE_AUX as u8)
        .await
        .expect("fork #1");
    c.launch(add_msg(&h1, &three, &s0, N))
        .await
        .expect("s0 = h1 + 3 (AUX)");
    c.capture_route_to(1u8).await.expect("back to COMPUTE #1");
    c.launch(add_msg(&h1, &h1, &r0, N))
        .await
        .expect("routed analog #1 (COMPUTE)");
    c.capture_join().await.expect("join #1");
    // 消费者必须在 join **之后**发射：join 的 wait 只影响之后的工作。
    c.launch(add_msg(&h1, &s0, &o0, N))
        .await
        .expect("consumer #1 = h1 + s0");

    // 第 2 段：同形，但输入是上一段的结果
    c.launch(add_msg(&o0, &one, &h2, N))
        .await
        .expect("h2 = o0 + 1");
    c.capture_route_to(STREAM_COMPUTE_AUX as u8)
        .await
        .expect("fork #2");
    c.launch(add_msg(&h2, &three, &s1, N))
        .await
        .expect("s1 = h2 + 3 (AUX)");
    c.capture_route_to(1u8).await.expect("back to COMPUTE #2");
    c.launch(add_msg(&h2, &h2, &r1, N))
        .await
        .expect("routed analog #2 (COMPUTE)");
    c.capture_join().await.expect("join #2");
    c.launch(add_msg(&h2, &s1, &o1, N))
        .await
        .expect("consumer #2 = h2 + s1");

    let gid = c.graph_end().await.expect("graph_end");
    c.graph_launch(gid).await.expect("replay");
    let got0 = read_f32(&mut c, &o0, 1).await[0];
    let got1 = read_f32(&mut c, &o1, 1).await[0];
    let got_h2 = read_f32(&mut c, &h2, 1).await[0];
    let got_s1 = read_f32(&mut c, &s1, 1).await[0];

    let forks = counter("graph.forks") - before_fork;
    let joins = counter("graph.joins") - before_join;
    eprintln!(
        "[repeat] o0={got0} h2={got_h2} s1={got_s1} o1={got1} · forks={forks} joins={joins} aux={} (dev={d})",
        counter("graph.aux_nodes")
    );

    assert_eq!(got0, 7.0, "第 1 段错:o0={got0}(期望 7)");
    assert_eq!(got_h2, 8.0, "第 2 段输入错:h2={got_h2}(期望 8)");
    assert_eq!(
        got1, 19.0,
        "第 2 段错:o1={got1}(期望 19)。若为 13 ⇒ AUX 第二次读到的是 h1 旧值(第二次 fork 没建边)"
    );
    assert_eq!(
        forks, 2,
        "图形账本只有 {forks} 条 fork(期望 2):`capture_join` 后没有把支流从 \
         `involved` 摘掉 ⇒ 第二次 `capture_route_to(AUX)` 不会重新建边"
    );
    assert_eq!(joins, 2, "join 边 {joins}(期望 2)");

    c.graph_destroy(gid).await.expect("graph_destroy");
    c.free(&[
        h0.id, one.id, three.id, h1.id, h2.id, s0.id, s1.id, o0.id, o1.id, r0.id, r1.id,
    ])
    .await
    .expect("free");
}
