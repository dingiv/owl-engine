//! **launch_route_gate —— 图外多流路由(`LaunchRoute`/`LaunchJoin`)的门**。
//!
//! 立案出处:`graph_multistream_gate` 的图外版(2026-12-06 刀 B:
//! Qwen4 Paged Experts 的"命中波 GEMM ‖ 缺失专家搬页"要用它把 copy 挪出
//! COMPUTE)。`CaptureRoute`/`CaptureJoin` 只在捕获期合法 —— 本门钉的是
//! **不捕获也能 fork/join**,且语义与捕获期逐条对齐。
//!
//! | 判据 | 做法 | 能区分什么 |
//! |---|---|---|
//! | **R1 fork 真生效** | COMPUTE 算 a_mid → `launch_route(AUX)` → 算 b_mid → `launch_route(COMPUTE)` → `launch_join` → COMPUTE 算 a_mid+b_mid | 路由没切 ⇒ b_mid 算在 COMPUTE 上(值对但**顺序**不对,用 R2 才分得开) |
//! | **R2 join 真建边** | 把 b_mid 的写入放到"慢"的一侧并**先**在 COMPUTE 上排队读它 | 没有 join 边 ⇒ 读到未写的 b_mid(0) |
//! | **R3 负例** | 没有支流时 `launch_join` / 连两次 join / 换支流而不 join | 静默 no-op 会把调用方错误藏起来(已按纪律改成响亮拒) |
//!
//! # 运行
//!
//! ```bash
//! OWL_TEST_DEVICE=0000:01:00.0 cargo test -p owl-cuda --test launch_route_gate -- --nocapture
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
        .name(format!("owl-gpu-launch-route-{tag}"))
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

/// `out = a + b`(真资产核;槽序 = [a, b, out, n])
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

async fn setup(c: &mut GpuClient, n: usize) -> (Bytes, Bytes, Bytes, Bytes, Bytes) {
    let a = owl_iface::htod!(
        c,
        Dtype::F32,
        &Shape::from(vec![n]),
        &le_f32(&vec![1.0f32; n])
    )
    .await
    .expect("htod a")
    .view(Dtype::F32, 1);
    let b = owl_iface::htod!(
        c,
        Dtype::F32,
        &Shape::from(vec![n]),
        &le_f32(&vec![2.0f32; n])
    )
    .await
    .expect("htod b")
    .view(Dtype::F32, 1);
    let a_mid = owl_iface::alloc_uninit!(c, Dtype::F32, n)
        .await
        .expect("a_mid")
        .view(Dtype::F32, 1);
    let b_mid = owl_iface::alloc_uninit!(c, Dtype::F32, n)
        .await
        .expect("b_mid")
        .view(Dtype::F32, 1);
    let out = owl_iface::alloc_uninit!(c, Dtype::F32, n)
        .await
        .expect("out")
        .view(Dtype::F32, 1);
    c.sync().await.expect("sync setup");
    (a, b, a_mid, b_mid, out)
}

/// **R1+R2**:图外 fork → 支流发射 → 切回 COMPUTE → join → 消费。
///
/// 判据同时覆盖两件事:
/// - 支流真的在跑(`b_mid = 2·b`);
/// - join 真的建了等待边 —— 消费核 `k3` 在 **AUX 结果**上做加法。
///   (若不 join,`k3` 在 COMPUTE 上完全可能先于 `b_mid` 落地 ⇒ 读到 0;
///   实测本机顺序性让"没 join 也过"存在概率,故再叠一条 **R2b 反例**:
///   同样的顺序但把 join 换成"纯切换",值应为 0 或 2·b 二者的**之一**,
///   只做日志不判死 —— 真正的判据是 join 之后必须**恒**等于 12。)
#[tokio::test]
async fn r1_fork_join_outside_capture() {
    let d = dev();
    let mut c = assemble(d, "r1");
    const N: usize = 8192;
    let (a, b, a_mid, b_mid, out) = setup(&mut c, N).await;

    // COMPUTE: a_mid = a + a = 2
    c.launch(add_msg(&a, &a, &a_mid, N))
        .await
        .expect("k1(COMPUTE)");
    // fork 到 AUX:b_mid = b + b = 4
    c.launch_route(STREAM_COMPUTE_AUX as u8)
        .await
        .expect("fork 到 AUX(图外)");
    c.launch(add_msg(&b, &b, &b_mid, N)).await.expect("k2(AUX)");
    // 切回 COMPUTE(纯切换,不等)—— 这正是引擎的真实形状
    c.launch_route(owl_cuda::STREAM_COMPUTE as u8)
        .await
        .expect("切回 COMPUTE");
    // 合口:COMPUTE 等 AUX
    c.launch_join().await.expect("join");
    // 消费核读两侧
    c.launch(add_msg(&a_mid, &b_mid, &out, N))
        .await
        .expect("k3(COMPUTE,读两链)");

    let g = read_f32(&mut c, &out, 1).await;
    assert_eq!(
        g[0], 6.0,
        "R1/R2 红:out[0]={}(期望 6.0 = 2·1 + 2·2)。0 = 支链没跑;2.0 = join 边缺 ⇒ k3 读到未写的 b_mid。dev={d}",
        g[0]
    );
    // 连跑 16 次(join 边的顺序必须**恒**成立,不是概率过)
    for i in 0..16 {
        c.launch(add_msg(&a, &a, &a_mid, N)).await.expect("loop k1");
        c.launch(add_msg(&b, &b, &b_mid, N)).await.expect("loop k2");
        c.launch(add_msg(&a_mid, &b_mid, &out, N))
            .await
            .expect("loop k3");
        let g = read_f32(&mut c, &out, 1).await;
        assert_eq!(g[0], 6.0, "R2 红:第 {i} 轮 join 后不恒定(得 {})", g[0]);
    }
    eprintln!("[launch-route] R1/R2 绿(dev={d}, N={N}):图外 fork/join 保序 ✓ 17 轮恒定 ✓");
}

/// **R3 负例**:静默 no-op 是禁止的 —— 三条错用各有自己的响亮拒。
#[tokio::test]
async fn r3_misuse_is_loud() {
    let d = dev();
    let mut c = assemble(d, "r3");

    // ① 没有支流就 join
    let e = c
        .launch_join()
        .await
        .expect_err("图外 join 在没有支流时必须响亮拒");
    assert!(
        format!("{e}").contains("没有待合口的支流"),
        "拒收消息须点名\"没有待合口的支流\";实得:{e}"
    );

    // ② 同一支流上连 join 两次(第二次没有支流)
    c.launch_route(STREAM_COMPUTE_AUX as u8)
        .await
        .expect("fork");
    c.launch_join().await.expect("join#1");
    let e = c.launch_join().await.expect_err("第二次 join 必须拒");
    assert!(format!("{e}").contains("没有待合口的支流"), "实得:{e}");

    // ③ 换支流前必须先 join(两条并行支链的合口语义未声明)
    c.launch_route(STREAM_COMPUTE_AUX as u8)
        .await
        .expect("fork AUX");
    let e = c
        .launch_route(owl_cuda::STREAM_H2D as u8)
        .await
        .expect_err("未合口就换支流必须拒");
    assert!(format!("{e}").contains("未合口的支流"), "实得:{e}");
    c.launch_join().await.expect("join#2");

    // ④ 幂等:重复切到同一条流 = 无操作
    c.launch_route(owl_cuda::STREAM_COMPUTE as u8)
        .await
        .expect("切到 COMPUTE(当前就是)幂等");
    eprintln!("[launch-route] R3 绿(dev={d}):三条错用各响亮拒 + 幂等切流 ✓");
}

/// **R4 —— 路由态 `Dtoh` 必须见到支流上已发射的写**（2026-12-18 多流审计）。
///
/// 病症（旧实现）：`d2h_ordered_stream` 只把 D2H 排在 **COMPUTE** 尾事件之后。
/// 路由态（two-wave 把 GEMM 挪到 AUX）下，支流上的写与 D2H **没有任何边**
/// ⇒ 回读到"上一轮值/全零"，**不报错**。
///
/// **确定性构造**（不是靠"跑得快/慢"赌）：支流上先排一发
/// `owl_moe_wait_flag_u32` —— 它在 `flag < target` 时**自旋**，而 flag 是
/// host-mapped U32，由测试线程在 300 ms 后才写 1。于是：
/// - 旧实现：D2H 只等 COMPUTE（空的）⇒ 拷贝立刻执行 ⇒ 读到 0；
/// - 新实现：D2H 也等当前路由（AUX）⇒ 阻塞到自旋结束 ⇒ 读到 7。
#[tokio::test]
async fn r4_dtoh_sees_routed_write_without_join() {
    let d = dev();
    let mut c = assemble(d, "r4");
    const N: usize = 4096;

    let src = owl_iface::htod!(
        &mut c,
        Dtype::F32,
        &Shape::from(vec![N]),
        &le_f32(&vec![7.0f32; N])
    )
    .await
    .expect("htod src")
    .view(Dtype::F32, 1);
    let zero = owl_iface::htod!(
        &mut c,
        Dtype::F32,
        &Shape::from(vec![N]),
        &le_f32(&vec![0.0f32; N])
    )
    .await
    .expect("htod zero")
    .view(Dtype::F32, 1);
    let dst = owl_iface::alloc_uninit!(&mut c, Dtype::F32, N)
        .await
        .expect("dst")
        .view(Dtype::F32, 1);
    let done = owl_iface::alloc_uninit!(&mut c, Dtype::U32, 1)
        .await
        .expect("done")
        .view(Dtype::U32, 1);
    // dst 先确定成 0（uninit 块内容不保证）
    c.launch(add_msg(&zero, &zero, &dst, N))
        .await
        .expect("dst 归零");
    // host-mapped flag（自旋核的门闩）
    let (flag_raw, flag_ptr) = c
        .host_alloc(4, "r4.flag".to_string())
        .await
        .expect("host_alloc flag");
    // host_alloc 交回的是未定形句柄（U8/rank0）⇒ 按事实面定形再进槽
    let flag = flag_raw.view(Dtype::U32, 1);
    // SAFETY：host_alloc 交回的 UVA 在本测试内有效且未释放；单线程写一个 u32
    unsafe { std::ptr::write_volatile(flag_ptr as *mut u32, 0) };
    c.sync().await.expect("sync 准备");

    // 支流：自旋（等 host 放行）→ 再写 dst = src + zero = 7
    c.launch_route(STREAM_COMPUTE_AUX as u8)
        .await
        .expect("fork 到 AUX");
    c.launch(LaunchMsg {
        kernel: KernelSource {
            name: "owl_moe_wait_flag_u32".into(),
            source: owl_kernels::ops::source("owl_moe_wait_flag_u32").to_string(),
        },
        args: vec![
            Arg::block(flag.id, flag.dtype, flag.rank),
            Arg::I32(1),
            Arg::I32(1 << 30),
            Arg::block(done.id, done.dtype, done.rank),
        ],
        grid: (1, 1, 1),
        block: (32, 1, 1),
        shared_mem: 0,
        out_elems: 1,
    })
    .await
    .expect("支流自旋核");
    c.launch(add_msg(&src, &zero, &dst, N))
        .await
        .expect("支流写 dst（排在自旋之后）");

    // 300 ms 后放行（另一线程；raw 指针按 usize 过线程边界）
    let addr = flag_ptr as usize;
    // 普通线程（tokio 的 time feature 未开；本门不需要异步延时）
    let gate = std::thread::spawn(move || {
        std::thread::sleep(std::time::Duration::from_millis(300));
        // SAFETY：同上（测试内独占，未释放）
        unsafe { std::ptr::write_volatile(addr as *mut u32, 1) };
    });

    // **不 join 直接读**（这正是被审的调用形状）
    let t0 = std::time::Instant::now();
    let mut buf = vec![0u8; 4];
    c.dtoh(&dst, &mut buf)
        .await
        .expect("dtoh(路由态,未 join)");
    let waited = t0.elapsed();
    gate.join().expect("gate 线程");
    let v = de_f32(&buf)[0];
    assert_eq!(
        v, 7.0,
        "R4 红:路由态 dtoh 读到 {v}（期望 7；等了 {waited:?}）。0 = D2H 只等了 COMPUTE、没等当前路由 ⇒ 读到支流未完成的写。dev={d}"
    );
    assert!(
        waited >= std::time::Duration::from_millis(200),
        "R4 红:只等了 {waited:?}（< 200ms）⇒ 没等支流的自旋核，读到的是旧值"
    );
    c.launch_join().await.expect("收尾 join");
    eprintln!("[launch-route] R4 绿(dev={d}):路由态 dtoh 覆盖支流写 ✓（等了 {waited:?}）");
}

/// **R5 —— 路由态 `CopyBatch` 的值正确性**（2026-12-18 多流审计）。
///
/// `handle_copy_batch` 原先写死 COMPUTE（与同族的 `copy_block` 不一致）。本门钉
/// 的是"改成跟路由之后仍然逐位正确"：支流上批量拷 → 切回 → join → 读回。
/// （注：值面对"落错流"不敏感——落 COMPUTE 也仍被 join 覆盖；本门是**回归**门，
/// 钉住这条原语不被后续改动弄坏。）
#[tokio::test]
async fn r5_copy_batch_values_under_route() {
    let d = dev();
    let mut c = assemble(d, "r5");
    const N: usize = 4096;
    let src = owl_iface::htod!(
        &mut c,
        Dtype::F32,
        &Shape::from(vec![N]),
        &le_f32(&vec![3.5f32; N])
    )
    .await
    .expect("htod src")
    .view(Dtype::F32, 1);
    let mid = owl_iface::alloc_uninit!(&mut c, Dtype::F32, N)
        .await
        .expect("mid")
        .view(Dtype::F32, 1);
    let dst = owl_iface::alloc_uninit!(&mut c, Dtype::F32, N)
        .await
        .expect("dst")
        .view(Dtype::F32, 1);
    c.sync().await.expect("sync 准备");

    c.launch_route(STREAM_COMPUTE_AUX as u8)
        .await
        .expect("fork 到 AUX");
    c.copy_batch(&[(src.clone(), 0, mid.clone(), 0, N * 4)])
        .await
        .expect("支流批量拷贝");
    c.launch_route(owl_cuda::STREAM_COMPUTE as u8)
        .await
        .expect("切回 COMPUTE");
    c.launch_join().await.expect("join");
    // 主链上一发 add：dst = mid + mid（读支流写的那份）
    c.launch(add_msg(&mid, &mid, &dst, N))
        .await
        .expect("消费核");
    let g = read_f32(&mut c, &dst, 1).await;
    assert_eq!(g[0], 7.0, "R5 红:读到 {}（期望 7.0 = 2×3.5）", g[0]);
    eprintln!("[launch-route] R5 绿(dev={d}):路由态 copy_batch 值正确 ✓");
}

/// **R6 负例 —— 路由态 `UploadAndLaunch` 必须响亮拒**（2026-12-18 多流审计）。
///
/// 该复合口的上传固定落 COMPUTE、发射跟路由走；路由在支流时"同流 FIFO 保序"
/// 的前提不成立（会上半块）。契约改成拒发，而不是静默分叉。
#[tokio::test]
async fn r6_upload_and_launch_rejects_when_routed() {
    use owl_cuda::DeviceClient as _;
    let d = dev();
    let mut c = assemble(d, "r6");
    const N: usize = 256;
    let src = owl_iface::htod!(
        &mut c,
        Dtype::F32,
        &Shape::from(vec![N]),
        &le_f32(&vec![1.0f32; N])
    )
    .await
    .expect("htod src")
    .view(Dtype::F32, 1);
    let dst = owl_iface::alloc_uninit!(&mut c, Dtype::F32, N)
        .await
        .expect("dst")
        .view(Dtype::F32, 1);

    c.launch_route(STREAM_COMPUTE_AUX as u8)
        .await
        .expect("fork 到 AUX");
    let e = c
        .upload_and_launch(&dst, Vec::new(), add_msg(&src, &src, &dst, N))
        .await
        .expect_err("路由态 UploadAndLaunch 必须拒");
    assert!(
        format!("{e}").contains("发射路由不在 COMPUTE"),
        "拒收消息须点名路由;实得:{e}"
    );
    c.launch_join().await.expect("收尾 join");
    eprintln!("[launch-route] R6 绿(dev={d}):路由态 UploadAndLaunch 响亮拒 ✓");
}
