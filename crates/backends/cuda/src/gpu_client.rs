//! GpuClient:客户端异步门面(对外唯一入口)。
//!
//! - 门面不感知设备内部形态(流注册表/账房/码头/编译缓存全在 server 侧);
//! - `submit` 把命令信封投进 server 队列,回执桥(Ack/Waiter)承接完成通知;
//! - server 侧 GPU API 全非阻塞 + 每流 reaper 阻塞收割,故 server 不因 GPU
//!   工作而停摆,客户端命令得以流水线化提交 —— await 的耗时 =
//!   「提交 + 该操作真实完成」,而非「提交 + 全队列串行」;
//! - **流管理**:`new_stream()` 要求 server 签发新流,此后原语带流 id
//!   (流内保序,流间并发;跨流依赖待事件边扩展)。

use crate::command::{Ack, Command, Waiter};
use crate::server::GpuServer;
use crate::state::{DeviceSelector, STREAM_COMPUTE, STREAM_H2D};
use owl_iface::command::{BatchOutcome, Command as DeviceCommand, Outcome};
use owl_iface::contract::{Arg, Bytes, DeviceClient, LaunchMsg};
use owl_iface::contract::{Connector, ModelError, SwapDir, SwapPiece, VramAccount, VramSnapshot};
use std::future::Future;
use std::sync::mpsc;

/// 待收的写 ack future（`pending_prev` / `pending_writes` 共用类型）。
type PendingWriteAck = std::pin::Pin<
    Box<dyn std::future::Future<Output = Result<(), owl_iface::contract::ModelError>> + Send>,
>;

pub struct GpuClient {
    tx: mpsc::Sender<Command>,
    /// 本设备显存账（与 `GpuServer` 共持；2026-10-24）
    vram: std::sync::Arc<VramAccount>,
    /// 诊断下沉口(与 GPU server 同一只;`sink()` 组装时同传双方)
    sink: owl_shared::log::LogSink,
    /// **设备代际缓存**(2026-10-27 代际单源):`device_arch()` 问到的值,
    /// 供同步面 `op_env()` 复读 —— 契约里的 `op_env` 是同步的,不能现场问 server。
    /// 未问过 = 未探测面(测试句柄);引擎 boot 必先问一次。
    arch: std::sync::OnceLock<owl_kernels::Arch>,
    /// **在飞的"写 ack"**（2026-12-16）：`HtodChunk` 的 ack 落点 = 该流排到此
    /// 处的**全部前序工作**（`notify` 流回调），在 COMPUTE 参数面上等于每拍白等
    /// 前几拍的核。写法改成"只发起、下一拍统一收"（源缓冲由 server 侧 pinned
    /// 池持有，生命周期不依赖调用方）⇒ host 不再为前序队列买单。
    /// **上一拍的写在飞 ack**（2026-12-16 两代账）。
    ///
    /// 病：`settle_pending_writes` 若把**本拍**刚发起的 ack 也一起收，等价于
    /// "每 chunk 边界等一次设备跑到本 chunk 末尾" ⇒ 主机被设备扣住一拍。
    /// 两代账把"收"限定在**上一拍**：本拍发的留到下一个边界，同流 FIFO 已经
    /// 保证数据序（回的只是"错误上报 + pinned 码头归还"）。
    pending_prev: std::sync::Mutex<Vec<PendingWriteAck>>,
    pending_writes: std::sync::Mutex<Vec<PendingWriteAck>>,
    /// **累积批的待提交队列**(`queue` 追加 / `flush` 一次提交;2026-10-21)。
    ///
    /// 语义:队列**属于句柄**,不跨克隆(`face_clone`/`loader_faces` 出来的
    /// 新句柄从空队列开始 —— 各句柄各攒各的,fl​ush 时各发各的批)。
    pending: Vec<DeviceCommand>,
}

impl Clone for GpuClient {
    /// 克隆 = **同一管道的新句柄**(队列不跟随 —— 见字段文档)。
    fn clone(&self) -> Self {
        Self {
            tx: self.tx.clone(),
            vram: self.vram.clone(),
            sink: self.sink,
            // 克隆 = 同一份设备事实(已探测过的代际跟着走)
            arch: self.arch.clone(),
            pending: Vec::new(),
            pending_prev: std::sync::Mutex::new(Vec::new()),
            pending_writes: std::sync::Mutex::new(Vec::new()),
        }
    }
}

/// 计时包封:记录 `submit → Ready` 的**等待**(分相 tag `srv.wait.<kind>`)。
/// 与 `srv.tx.<kind>`(入队)、`srv.op.<kind>`(服务端处理)三段拼起来
/// 就是客户端观测的那一段 —— 差值即唤醒延迟(见 perf-framework §十)。
struct TimedWaiter<T> {
    inner: Waiter<T>,
    t0: Option<std::time::Instant>,
    sink: owl_shared::log::LogSink,
    kind: &'static str,
}

impl<T: Send + 'static> Future for TimedWaiter<T> {
    type Output = T;
    fn poll(self: std::pin::Pin<&mut Self>, cx: &mut std::task::Context<'_>) -> std::task::Poll<T> {
        // SAFETY:inner 不被移动(结构体自持,pin 投影到字段)
        let this = unsafe { self.get_unchecked_mut() };
        let inner = unsafe { std::pin::Pin::new_unchecked(&mut this.inner) };
        match inner.poll(cx) {
            std::task::Poll::Ready(v) => {
                if let Some(t0) = this.t0.take() {
                    this.sink
                        .timer(&format!("srv.wait.{}", this.kind), t0.elapsed());
                }
                std::task::Poll::Ready(v)
            }
            std::task::Poll::Pending => std::task::Poll::Pending,
        }
    }
}

impl GpuClient {
    /// client 构造函数:**纯句柄**(管道的 client 端;管道由外部组装者
    /// 创建后分别传入 server 与 client,双方都不自创管道)。
    ///
    /// ⚠️ 手工组装路径下本句柄持有一份**独立空账**;需要与 server 共账
    /// (引擎 boot 读快照)时用 [`Self::spawn_with`] 或
    /// [`Self::with_sink_vram`]。
    pub fn new(tx: mpsc::Sender<Command>) -> Self {
        Self {
            tx,
            vram: std::sync::Arc::new(VramAccount::new()),
            sink: owl_shared::log::LogSink::none(),
            arch: std::sync::OnceLock::new(),
            pending: Vec::new(),
            pending_prev: std::sync::Mutex::new(Vec::new()),
            pending_writes: std::sync::Mutex::new(Vec::new()),
        }
    }

    /// 带下沉口构造(组装糖/spawn_with 用;两侧同 sink)
    pub fn with_sink(tx: mpsc::Sender<Command>, sink: owl_shared::log::LogSink) -> Self {
        Self::with_sink_vram(tx, sink, std::sync::Arc::new(VramAccount::new()))
    }

    /// 带下沉口 + **显式设备账**(server/client 共持同一份;测试/手工组装用)
    pub fn with_sink_vram(
        tx: mpsc::Sender<Command>,
        sink: owl_shared::log::LogSink,
        vram: std::sync::Arc<VramAccount>,
    ) -> Self {
        Self {
            tx,
            vram,
            sink,
            arch: std::sync::OnceLock::new(),
            pending: Vec::new(),
            pending_prev: std::sync::Mutex::new(Vec::new()),
            pending_writes: std::sync::Mutex::new(Vec::new()),
        }
    }

    /// **块账按名清单**(诊断查询面;2026-10-16 全量记名)。
    ///
    /// 纯读命令:不碰设备/不改块账,捕获期也放行。给 OOM 排障与
    /// 回归门用 —— "谁占着"的唯一直接答案(总量三账只能答"多满")。
    /// `top` = 列多少类名字(字节降序);未命名块单独计数并上屏。
    pub async fn ledger_report(&self, top: usize) -> Result<String, ModelError> {
        self.submit(move |ack| Command::LedgerReport { top, ack })?
            .await
    }

    /// **显存现场 JSON**(块账 + 家族 scratch;OOM 落盘同一序列化器)。
    /// 纯读、捕获期放行;给脚本/跨时间比对用。
    pub async fn ledger_json(&self) -> Result<String, ModelError> {
        self.submit(move |ack| Command::LedgerJson { ack })?.await
    }

    /// 投递信封,返回回执 Future(client 侧 `.await`)。
    ///
    /// Future 的 resolve 时机由 server 决定(见模块注释的语义分级):
    /// - launch/alloc:issue 即 send → 立即 resolve(fire-and-forget)
    /// - htod/dtoh/sync:host 回调/栅栏后 send → pending 至 GPU 真完成
    ///   pending 期间 waker 挂起,不占执行线程。
    fn submit<T: Send + 'static>(
        &self,
        build: impl FnOnce(Ack<Result<T, ModelError>>) -> Command,
    ) -> Result<impl Future<Output = Result<T, ModelError>>, ModelError> {
        let (ack, waiter): (Ack<_>, Waiter<_>) = Ack::pair();
        let cmd = build(ack);
        let kind = cmd.kind();
        // ① 入队(客户端侧):锁 mpsc + 唤醒服务端线程
        let t_tx = if self.sink.timing() {
            Some(std::time::Instant::now())
        } else {
            None
        };
        self.tx.send(cmd).map_err(|_| ModelError::ServerClosed)?;
        if let Some(t0) = t_tx {
            self.sink.timer(&format!("srv.tx.{kind}"), t0.elapsed());
        }
        // ② 等回执(含服务端出队/处理/回执唤醒全程;`srv.wait − srv.op − srv.queue`
        //    = 回执侧的唤醒延迟)
        Ok(TimedWaiter {
            inner: waiter,
            t0: if self.sink.timing() {
                Some(std::time::Instant::now())
            } else {
                None
            },
            sink: self.sink,
            kind,
        })
    }
}

/// 组装糖(便捷路径):一键建管道 + 起 server 线程 + boot 握手。
/// 手工组装等价于:
/// ```text
/// let (tx, rx) = mpsc::channel();
/// let server = GpuServer::new(rx, ordinal, Some(boot));
/// let client = GpuClient::new(tx);
/// thread::spawn(move || server.run());
/// ```
impl GpuClient {
    /// 组装糖(便捷路径):一键建管道 + 起 server 线程 + boot 握手。
    /// 手工组装等价于:
    /// ```text
    /// let (tx, rx) = mpsc::channel();
    /// let server = GpuServer::new(rx, selector, Some(boot));
    /// let client = GpuClient::new(tx);
    /// thread::spawn(move || server.run());
    /// ```
    pub fn spawn(selector: DeviceSelector) -> Result<Self, String> {
        Self::spawn_with(
            selector,
            crate::state::DiagOpts::default(),
            false,
            owl_shared::log::LogSink::none(),
        )
    }

    /// 带设备诊断选项组装(显式依赖律入口;engine 经 EngineKnobs 传入)
    pub fn spawn_with(
        selector: DeviceSelector,
        diag: crate::state::DiagOpts,
        debug: bool,
        sink: owl_shared::log::LogSink,
    ) -> Result<Self, String> {
        let (tx, rx) = mpsc::channel::<Command>();
        let (boot_tx, boot_rx) = mpsc::channel::<Result<(), String>>();
        let vram = std::sync::Arc::new(VramAccount::new());
        // **线程名必须显式**(2026-11-03):不定名 ⇒ 新线程 `comm` 继承创建者
        // (engine-executor)⇒ `/proc/<pid>/task/*/comm` 里一堆同名线程,排障时
        // 分不清"设备面"与"引擎面"。命名 = `owl-gpu-<sel>-server`(与派发线程
        // `owl-gpu-<sel>-dispatch` 成对)。注意:必须在 `selector` 被 move 之前算。
        // 短名(≤15 字符 —— `comm` 会被内核截断):`owl-dev{tag}-srv` / 派发线程
        // `owl-dev{tag}-dsp`,一眼分得开。
        let thread_name = match &selector {
            crate::state::DeviceSelector::Uuid(u) => format!("owl-dev-u{:02x}-srv", u[0]),
            crate::state::DeviceSelector::Ordinal(o) => format!("owl-dev-o{o}-srv"),
        };
        let server = GpuServer::with_diag_sink_vram(
            rx,
            selector,
            Some(boot_tx),
            diag,
            debug,
            sink,
            vram.clone(),
        );
        std::thread::Builder::new()
            .name(thread_name)
            .spawn(move || {
                // server 收摊 → 账房/图注册表随 ctx 析构,派发线程排空后退出。
                //
                // ⚠️ **不许丢弃 Err**(2026-10-15;AGENTS 纪律:可失败返回值不可丢弃):
                // 原为 `let _ = server.run();` —— 拒启/致命错误在此静默,叠加当时
                // "握手过早"缺陷后表现为"进程活着、无监听、日志无声"(A13 负例门
                // 实测:54 线程存活 / health 无响应)。现裸 eprintln(不经级别门,
                // 拒启是运维必须看见的事件)。
                if let Err(e) = server.run() {
                    owl_shared::log_error!("gpu-client", "server 线程退出(Err): {e}");
                }
            })
            .map_err(|e| format!("server 线程启动失败: {e}"))?;
        boot_rx
            .recv()
            .map_err(|e| format!("server boot 通道关闭: {e}"))??;
        Ok(Self::with_sink_vram(tx, sink, vram))
    }

    // ── peer 面(TP2 S1 壳子;设计 `docs/arch/TP2-施工设计.md` §2)────────
    //
    // 客户端与 server 两侧对称落地;执行臂见 `server/peer.rs`(现为结构化桩)。
    // 客户端**不吞错**:桩路径会把 server 的结构化错误原样透传给调用方。

    /// **PeerShared 分配**(S1):VMM 拼块 + 本地 RW 授予;
    /// 返回 `(块句柄, 对端可导入凭据)`,凭据交给对端的 [`Self::peer_import`]。
    ///
    /// 单笔额度门在 server 侧(BAR1−64MiB;硬上限 192MiB)——**超限响亮拒**。
    pub async fn peer_alloc(
        &self,
        bytes: usize,
        name: impl Into<String>,
    ) -> Result<(Bytes, Vec<u8>), ModelError> {
        let name = name.into();
        self.submit(move |ack| Command::PeerAlloc { bytes, name, ack })?
            .await
    }

    /// **对端映射**(S1):把凭据导入为本卡 VA 别名(返回别名块句柄)。
    /// **导入对端分配(只读)** —— v1 语义:本端只读对端 staging。
    pub async fn peer_import(
        &self,
        credential: Vec<u8>,
        bytes: usize,
        peer_uuid: impl Into<String>,
        name: impl Into<String>,
    ) -> Result<Bytes, ModelError> {
        self.peer_import_ex(credential, bytes, peer_uuid, name, false)
            .await
    }

    /// **导入对端分配(可写)** —— push 协议前置:本端要 `st.global` 写对端槽
    /// (TP2 施工设计 §36.6:实测 `cuMemSetAccess(self, PROT_READWRITE)` 在导入的
    /// 对端映射上可成,且 posted 写逐字节落地)。
    pub async fn peer_import_rw(
        &self,
        credential: Vec<u8>,
        bytes: usize,
        peer_uuid: impl Into<String>,
        name: impl Into<String>,
    ) -> Result<Bytes, ModelError> {
        self.peer_import_ex(credential, bytes, peer_uuid, name, true)
            .await
    }

    async fn peer_import_ex(
        &self,
        credential: Vec<u8>,
        bytes: usize,
        peer_uuid: impl Into<String>,
        name: impl Into<String>,
        rw: bool,
    ) -> Result<Bytes, ModelError> {
        let (peer_uuid, name) = (peer_uuid.into(), name.into());
        self.submit(move |ack| Command::PeerImport {
            credential,
            bytes,
            peer_uuid,
            name,
            rw,
            ack,
        })?
        .await
    }

    /// **peer 资源释放**(S1;D2 = 显式释放 + Drop 兜底)。
    pub async fn peer_release(&self, ids: Vec<u64>) -> Result<(), ModelError> {
        self.submit(move |ack| Command::PeerRelease { ids, ack })?
            .await
    }

    /// **pinned host-mapped 分配**(host relay;2026-11-04)。
    /// 返回 `(块句柄, host 地址)`;host 地址交给同进程对端 [`Self::host_attach`]。
    /// 不依赖 P2P/BAR1;分配期(建图前)调用。
    pub async fn host_alloc(
        &self,
        bytes: usize,
        name: impl Into<String>,
    ) -> Result<(Bytes, u64), ModelError> {
        let name = name.into();
        self.submit(move |ack| Command::HostAlloc { bytes, name, ack })?
            .await
    }

    /// **attach 到已有 host-mapped 段**(不拥有、不 free;同进程/UVA)。
    pub async fn host_attach(
        &self,
        host: u64,
        bytes: usize,
        name: impl Into<String>,
    ) -> Result<Bytes, ModelError> {
        let name = name.into();
        self.submit(move |ack| Command::HostAttach {
            host,
            bytes,
            name,
            ack,
        })?
        .await
    }

    /// **host-mapped 释放**(owner free_host;attach 只销账;图租约拒收)。
    pub async fn host_release(&self, ids: Vec<u64>) -> Result<(), ModelError> {
        self.submit(move |ack| Command::HostRelease { ids, ack })?
            .await
    }

    /// 优雅关机:server 进入 Closing —— 排空积压(结构化拒绝)+ 设备栅栏
    /// 后线程退出。本调用回执 = 关机流程已启动并完成排空。
    pub async fn close(&self) -> Result<(), ModelError> {
        self.submit(move |ack| Command::Close { ack })?.await
    }
}

impl GpuClient {
    /// ★ **捕获期发射路由**(图内 fork/join;2026-10-18;B1 门)。
    ///
    /// `sid`:0=H2D · 1=COMPUTE · 2=D2H · **3=COMPUTE_AUX**(与 `state::STREAM_*`
    /// 同源)。只在捕获期合法 —— 它会把后续 `Launch`/`CopyBlock`/`Memset` 路由到
    /// 目标流,并在图上留一条 fork 依赖边。
    ///
    /// **固有方法(不进 `DeviceClient` 契约)**:多流是 CUDA 后端的调度能力,
    /// CPU face 无此概念。
    pub async fn capture_route_to(&mut self, sid: u8) -> Result<(), ModelError> {
        self.submit(move |ack| Command::CaptureRoute { sid, ack })?
            .await
    }

    /// ★ **捕获期的 join**(主链等支链;2026-10-18):当前路由流 → origin 建一条依赖边,
    /// 路由切回 origin。与 `capture_route_to` 分工见其文档(拿它当"切流程"用 = 串行化)。
    pub async fn capture_join(&mut self) -> Result<(), ModelError> {
        self.submit(move |ack| Command::CaptureJoin { ack })?.await
    }
}

impl GpuClient {
    /// 队列守卫:有待提交命令 ⇒ **结构化拒**(调用方先 `flush`)。
    fn ensure_flushed(&self) -> Result<(), ModelError> {
        if self.pending.is_empty() {
            return Ok(());
        }
        Err(ModelError::Msg(format!(
            "命令面:还有 {} 条命令未提交(先 `flush()`;不隐式多跑一次往返)",
            self.pending.len()
        )))
    }
}

/// 小工具 + **上传/写槽内核的固有实现面**(trait impl 之外;两个流选择口共用)。
fn f32_bytes(data: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(data.len() * 4);
    for f in data {
        bytes.extend_from_slice(&f.to_le_bytes());
    }
    bytes
}

fn sid_of(stream: owl_iface::contract::UpStream) -> u8 {
    (match stream {
        owl_iface::contract::UpStream::H2d => STREAM_H2D,
        owl_iface::contract::UpStream::Compute => STREAM_COMPUTE,
    }) as u8
}

impl GpuClient {
    /// 单块写入(落点流可选)
    async fn write_chunk_on(
        &mut self,
        stream: owl_iface::contract::UpStream,
        block: u64,
        offset_bytes: usize,
        bytes: Vec<u8>,
    ) -> Result<(), ModelError> {
        let sid = sid_of(stream);
        let fut = self.submit(move |ack| Command::HtodChunk {
            block,
            offset_bytes,
            data: bytes,
            stream: sid,
            ack,
        })?;
        // **不 await**：ack 只是"前序工作都跑完了"的信号，不是数据就绪的必要
        // 条件（同流 FIFO 已保证读方在写之后）。下一拍由 `settle_pending_writes`
        // 统一收，错误在那里响亮上抛。
        self.pending_writes
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .push(Box::pin(fut));
        Ok(())
    }

    /// 批量写入(落点流可选)
    async fn write_chunks_on(
        &mut self,
        stream: owl_iface::contract::UpStream,
        writes: Vec<(u64, usize, Vec<u8>)>,
    ) -> Result<(), ModelError> {
        let sid = sid_of(stream);
        self.submit(move |ack| Command::HtodChunks {
            writes,
            stream: sid,
            ack,
        })?
        .await
    }
}

impl DeviceClient for GpuClient {
    /// 复用 server 的 `LedgerReport`（纯读、捕获期放行）：给闭合审计/OOM 排障答
    /// "谁占着"。没有第二套序列化器 —— 与 OOM 落盘/测试门同一份事实。
    async fn alloc_census_report(&self, top: usize) -> Option<String> {
        self.ledger_report(top).await.ok()
    }

    /// **非阻塞归还**：发 `Command::Free` 后把 ack future 挂进 `pending_writes`，
    /// 由 `settle_pending_writes` 两代口径统一收并上抛错误。命令已按序进入
    /// 服务端信箱（同客户端 FIFO ⇒ 后续 alloc/launch 都在 Free 之后），且
    /// 设备侧复用的新写/发射与旧消费者同 COMPUTE 流保序。
    #[allow(clippy::manual_async_fn)]
    fn free_queued(
        &mut self,
        ids: &[u64],
    ) -> impl std::future::Future<Output = Result<(), owl_iface::contract::ModelError>> + Send
    {
        let ids = ids.to_vec();
        let fut = if ids.is_empty() {
            None
        } else {
            Some(self.submit(move |ack| crate::command::Command::Free { ids, ack }))
        };
        async move {
            if let Some(r) = fut {
                let fut = r?;
                self.pending_writes
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .push(Box::pin(async move { fut.await.map(|_| ()) }));
            }
            Ok(())
        }
    }

    fn write_bytes_on_deferred(
        &mut self,
        stream: owl_iface::contract::UpStream,
        dst: &owl_iface::contract::Bytes,
        offset_bytes: usize,
        data: Vec<u8>,
    ) -> std::pin::Pin<
        Box<dyn std::future::Future<Output = Result<(), owl_iface::contract::ModelError>> + Send>,
    > {
        let id = dst.id;
        let sid = sid_of(stream);
        let fut = self.submit(move |ack| Command::HtodChunk {
            block: id,
            offset_bytes,
            data,
            stream: sid,
            ack,
        });
        Box::pin(async move { fut?.await })
    }

    /// **记账式写**（2026-12-16）：回执不当场等，改挂进 `pending_writes`，
    /// 由下一个 chunk 边界的 `settle_pending_writes` 统一收并上抛错误。
    ///
    /// 为什么安全：`HtodChunk` 的 ack 落点 = "该流排到该处的全部前序工作"，
    /// 而这些表只被**同一条流**上紧随其后的核读 ⇒ 同流 FIFO 已结构性保序，
    /// 回执只用于"捞错误 + 归还 pinned 码头"（码头由服务端 `finish` 持有，
    /// 不因早回执而提前复用）。
    fn write_bytes_on_queued(
        &mut self,
        stream: owl_iface::contract::UpStream,
        dst: &owl_iface::contract::Bytes,
        offset_bytes: usize,
        data: Vec<u8>,
    ) -> impl std::future::Future<Output = Result<(), owl_iface::contract::ModelError>> + Send {
        let id = dst.id;
        let sid = sid_of(stream);
        let fut = self.submit(move |ack| Command::HtodChunk {
            block: id,
            offset_bytes,
            data,
            stream: sid,
            ack,
        });
        async move {
            let fut = fut?;
            self.pending_writes
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .push(Box::pin(async move { fut.await.map(|_| ()) }));
            Ok(())
        }
    }

    fn settle_pending_writes(
        &mut self,
    ) -> impl std::future::Future<Output = Result<(), owl_iface::contract::ModelError>> + Send {
        // **两代账**：本拍新挂的 ack 留到下一个边界；这里只收**上一拍**那批
        //（它们对应的设备工作早已在流序上排在本 chunk 之前）。
        let (pend, cur) = {
            let mut cur = self
                .pending_writes
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            let mut prev = self.pending_prev.lock().unwrap_or_else(|p| p.into_inner());
            (std::mem::take(&mut *prev), std::mem::take(&mut *cur))
        };
        {
            let mut prev = self.pending_prev.lock().unwrap_or_else(|p| p.into_inner());
            *prev = cur;
        }
        async move {
            for f in pend {
                f.await?;
            }
            Ok(())
        }
    }

    fn write_bytes_on(
        &mut self,
        stream: owl_iface::contract::UpStream,
        dst: &owl_iface::contract::Bytes,
        offset_bytes: usize,
        data: Vec<u8>,
    ) -> impl std::future::Future<Output = Result<(), owl_iface::contract::ModelError>> + Send {
        let id = dst.id;
        async move { self.write_chunk_on(stream, id, offset_bytes, data).await }
    }

    fn peer_alloc(
        &mut self,
        bytes: usize,
        name: &str,
    ) -> impl std::future::Future<
        Output = Result<(owl_iface::contract::Bytes, Vec<u8>), owl_iface::contract::ModelError>,
    > + Send {
        let name = name.to_string();
        async move { GpuClient::peer_alloc(self, bytes, name).await }
    }

    fn peer_import(
        &mut self,
        credential: Vec<u8>,
        bytes: usize,
        peer_uuid: &str,
        name: &str,
    ) -> impl std::future::Future<
        Output = Result<owl_iface::contract::Bytes, owl_iface::contract::ModelError>,
    > + Send {
        let (peer_uuid, name) = (peer_uuid.to_string(), name.to_string());
        async move { GpuClient::peer_import(self, credential, bytes, peer_uuid, name).await }
    }

    async fn peer_release(&mut self, ids: Vec<u64>) -> Result<(), owl_iface::contract::ModelError> {
        GpuClient::peer_release(self, ids).await
    }
    fn vram_snapshot(&self) -> VramSnapshot {
        self.vram.snapshot()
    }

    /// host-mapped 段（委托本类型的固有方法；PLE 大表用）。
    async fn host_alloc(&mut self, bytes: usize, name: String) -> Result<(Bytes, u64), ModelError> {
        GpuClient::host_alloc(self, bytes, name).await
    }

    async fn host_attach(
        &mut self,
        host: u64,
        bytes: usize,
        name: String,
    ) -> Result<Bytes, ModelError> {
        GpuClient::host_attach(self, host, bytes, name).await
    }

    async fn host_release(&mut self, ids: Vec<u64>) -> Result<(), ModelError> {
        GpuClient::host_release(self, ids).await
    }
    /// **设备代际**(代际真值;与 `sm_count` 同族:纯属性查询、无 GPU 活)。
    ///
    /// 查询结果**缓存**在该句柄:契约的同步面 `op_env()` 从这里复读
    /// (否则每个句柄都要现场问一次,且捕获期/装载前没法 ask)。
    async fn device_arch(&mut self) -> Result<owl_kernels::Arch, ModelError> {
        let arch = self.submit(move |ack| Command::DeviceArch { ack })?.await?;
        // 竞态无意义:一次 boot 只问一次;已缓存时以先到者为准(设备不会换)
        let _ = self.arch.set(arch);
        Ok(arch)
    }

    /// **执行环境提供**(被动律:感知在本侧/boot,kernels 零探测)。
    ///
    /// 代际 = [`Self::device_arch`] 问到的真值(未问过 = 测试句柄,落
    /// [`owl_kernels::Arch::DEFAULT`] —— 生产路径引擎 boot **必先**问一次,
    /// 所以这里的兜底不会落到真机上)。
    fn op_env(&self) -> Option<owl_kernels::driver::OpEnv> {
        let arch = *self.arch.get().unwrap_or(&owl_kernels::Arch::DEFAULT);
        Some(owl_kernels::driver::OpEnv {
            hw: owl_kernels::driver::Hw { arch },
            page: 0, // 页项由解释器从页策略单源补齐(kv_paged_policy)
            // 几何事实由引擎 boot 从 ModelDims 合入(EnvProvider::op_env)
            head_dim: 0,
            grp: 0,
        })
    }

    /// 能力自述:GPU 后端可发射设备 kernel(RepackPath 能力否决项 = true)
    fn device_kernels(&self) -> bool {
        true
    }

    /// **单条设备命令**(契约唯一执行入口;2026-10-21)。
    ///
    /// 信箱里落的仍是既有细粒度信封 —— 载荷映射/回执变换全部收敛在
    /// [`crate::command::envelope_of`](单一真源,服务端批的逐条派发也用它)。
    async fn exec(&mut self, cmd: DeviceCommand) -> Result<Outcome, ModelError> {
        // **队列非空 ⇒ 响亮拒**(用户裁决 2026-10-21):不许隐式多跑一次往返,
        // 也不许在调用方不知情时改变顺序承诺。
        self.ensure_flushed()?;
        // 槽序契约前置校验(与 launch.rs 的"最后一个 Block"回传一致)。
        // **响亮拒,不用 debug_assert**(2026-10-17 审查):无 Block 实参 = 调用点
        // 违约,而 release 档 debug_assert 静默放行 ⇒ 服务端 `out_id` 退化成 0,
        // 错在很远处才现形。命令面收口后,这条校验收在这一条咽喉。
        if let DeviceCommand::Launch { msg } = &cmd {
            if !msg.args.iter().any(|a| matches!(a, Arg::Block { .. })) {
                return Err(ModelError::Msg(format!(
                    "launch 契约违约:实参里没有任何 Block(核 {})",
                    msg.kernel.name
                )));
            }
        }
        self.submit(move |ack| crate::command::envelope_of(cmd, ack))?
            .await
    }

    /// **原生批**:整批装进**一条**信箱消息(一次入队 + 一次回执)。
    /// 服务端看见 Vec<Command>,逐条派发后统一回执(join 在 server 侧)。
    async fn exec_batch(&mut self, cmds: Vec<DeviceCommand>) -> Result<BatchOutcome, ModelError> {
        self.ensure_flushed()?;
        self.submit(move |ack| Command::Batch { cmds, ack })?.await
    }

    /// **追加到待提交批**(不入信箱;结果见 `flush` 的 `outcomes[i]`)。
    fn queue(&mut self, cmd: DeviceCommand) -> Result<usize, ModelError> {
        let i = self.pending.len();
        self.pending.push(cmd);
        Ok(i)
    }

    /// **提交并等待本批**:一条信箱消息 + 一次回执(空批 = 零往返)。
    async fn flush(&mut self) -> Result<BatchOutcome, ModelError> {
        if self.pending.is_empty() {
            return Ok(BatchOutcome::empty());
        }
        let cmds = std::mem::take(&mut self.pending);
        let fut = self.submit(move |ack| Command::Batch { cmds, ack })?;
        // **不在发射路径上等 ack**（2026-12-16）：`Batch` 的 ack 落点同样是
        // "该流排到此处的全部前序工作" ⇒ 在 prefill 的每 chunk 发射里等它 =
        // 每拍白等前几拍的核（实测 `pp.chunk.eval` 57 ms 就是这个）。
        // 同流 FIFO 已保证数据序；错误由下一个 chunk 边界的
        // `settle_pending_writes` 统一上抛（`prefill_chunk_enqueue` 入口）。
        self.pending_writes
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .push(Box::pin(async move { fut.await.map(|_| ()) }));
        Ok(BatchOutcome::empty())
    }

    /// **窗内自产块由后端回收**(契约三条见 trait 文档):捕获期 `alloc` 走
    /// `carve_block`(slab 切片),`graph_destroy`/`graph_abort`/空窗失败三处
    /// 都把窗内自产块整批移出块账房。
    fn window_blocks_auto_reclaimed(&self) -> bool {
        true
    }

    async fn alloc_pinned(
        &mut self,
        bytes: usize,
        name: &str,
    ) -> Result<Box<dyn owl_iface::contract::PinnedRegion + Send>, ModelError> {
        let nm = name.to_string();
        self.submit(move |ack| Command::AllocPinned {
            bytes,
            name: nm,
            ack,
        })?
        .await
    }

    /// **staging 池预热**(2026-10-27):段大小与 `swap_out` 的 `STAGE_SEG` 同源。
    async fn prewarm_pinned(&mut self, bytes: usize) -> Result<(usize, usize), ModelError> {
        self.submit(move |ack| Command::PinnedPrewarm {
            bytes,
            seg: crate::server::STAGE_SEG,
            ack,
        })?
        .await
    }

    async fn upload_pinned_on(
        &mut self,
        stream: owl_iface::contract::UpStream,
        buf: Box<dyn owl_iface::contract::PinnedRegion + Send>,
        dst: &Bytes,
        offset_bytes: usize,
        len_bytes: usize,
    ) -> Result<(), ModelError> {
        let sid = sid_of(stream);
        let dst = dst.clone();
        self.submit(move |ack| Command::UploadPinned {
            buf,
            dst,
            offset_bytes,
            len_bytes,
            stream: sid,
            ack,
        })?
        .await
    }

    /// **跨流依赖栅栏**（2026-12-18；见 `owl_iface::contract::UpStream` 的律）。
    ///
    /// 语义 = `from` 流记事件 → 其余流 `waitEvent`：**设备端排队、零 host 阻塞**，
    /// 不需要像 `sync` 那样把全设备排干。捕获期由 server 响亮拒
    /// （`cuStreamWaitEvent` 不可捕获）。
    async fn fence_streams(
        &mut self,
        from: owl_iface::contract::UpStream,
    ) -> Result<(), ModelError> {
        let sid = sid_of(from);
        self.submit(move |ack| Command::Fence { from: sid, ack })?
            .await
    }

    /// **跨流序记账**（诊断/门）：`(h2d 记账块数, 自动补序次数)`。
    ///
    /// 只有 `tests/stream_order_gate.rs` 用 —— 让"server 真的为跨流消费者插了
    /// 等待"成为可断言事实（不是靠"这次恰好没坏"）。
    async fn stream_order_stats(&mut self) -> Result<(u64, u64), ModelError> {
        self.submit(move |ack| Command::StreamOrderStats { ack })?
            .await
    }

    async fn write_block_f32_on(
        &mut self,
        stream: owl_iface::contract::UpStream,
        dst: &Bytes,
        offset_elems: usize,
        data: &[f32],
    ) -> Result<(), ModelError> {
        self.write_chunk_on(stream, dst.id, offset_elems * 4, f32_bytes(data))
            .await
    }

    async fn write_blocks_f32_on(
        &mut self,
        stream: owl_iface::contract::UpStream,
        writes: &[(&Bytes, usize, &[f32])],
    ) -> Result<(), ModelError> {
        let writes: Vec<(u64, usize, Vec<u8>)> = writes
            .iter()
            .map(|(b, off, data)| (b.id, off * 4, f32_bytes(data)))
            .collect();
        self.write_chunks_on(stream, writes).await
    }

    async fn write_block_f32(
        &mut self,
        dst: &Bytes,
        offset_elems: usize,
        data: &[f32],
    ) -> Result<(), ModelError> {
        self.write_chunk_on(
            owl_iface::contract::UpStream::H2d,
            dst.id,
            offset_elems * 4,
            f32_bytes(data),
        )
        .await
    }

    fn loader_faces(&self, k: usize) -> Option<Vec<Self>>
    where
        Self: Sized + Clone,
    {
        Some((0..k).map(|_| self.clone()).collect())
    }

    async fn copy_block_at(
        &mut self,
        src: &Bytes,
        src_off_bytes: usize,
        dst: &Bytes,
        dst_off_bytes: usize,
        len_bytes: usize,
    ) -> Result<(), ModelError> {
        let (src, dst) = (src.id, dst.id);
        self.submit(move |ack| Command::CopyBlock {
            src,
            src_off_bytes,
            dst,
            dst_off_bytes,
            len_bytes,
            ack,
        })?
        .await
    }

    fn face_clone(&self) -> Option<Self> {
        Some(self.clone())
    }

    async fn copy_batch(
        &mut self,
        copies: &[(Bytes, usize, Bytes, usize, usize)],
    ) -> Result<(), ModelError> {
        let flat: Vec<(u64, usize, u64, usize, usize)> = copies
            .iter()
            .map(|(s, so, d, doff, l)| (s.id, *so, d.id, *doff, *l))
            .collect();
        self.submit(move |ack| Command::CopyBatch { copies: flat, ack })?
            .await
    }

    /// **记账式批量拷贝**（2026-12-16）：回执不在此刻等，挂进 `pending_writes`。
    ///
    /// 安全性同 `write_bytes_on_queued`：命令已按序进服务端信道（同流 FIFO）；
    /// 回执只用于"捞错误 + 保证前序 pins 不堆"，由下一个 chunk 边界的
    /// `settle_pending_writes` 统一收。
    fn copy_batch_queued(
        &mut self,
        copies: &[(Bytes, usize, Bytes, usize, usize)],
    ) -> impl std::future::Future<Output = Result<(), ModelError>> + Send {
        let flat: Vec<(u64, usize, u64, usize, usize)> = copies
            .iter()
            .map(|(s, so, d, doff, l)| (s.id, *so, d.id, *doff, *l))
            .collect();
        let fut = self.submit(move |ack| Command::CopyBatch { copies: flat, ack });
        async move {
            let fut = fut?;
            self.pending_writes
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .push(Box::pin(async move { fut.await.map(|_| ()) }));
            Ok(())
        }
    }

    /// **复合分配申请**（2026-12-17）：一条命令 → 服务端算布局、分配、发 arena id。
    ///
    /// 客户端只拿走 `(arena, manifest.cap)`；段偏移留在服务端账上
    /// （这就是"客户端不可能算错偏移"的结构保证）。
    async fn alloc_layout(
        &mut self,
        segs: &[owl_iface::contract_vocab::SegDecl],
        total_hint: usize,
        name: &str,
    ) -> Result<(u64, owl_iface::contract_vocab::ArenaManifest), ModelError> {
        let segs = segs.to_vec();
        let name = name.to_string();
        self.submit(move |ack| Command::AllocLayout {
            total_hint,
            segs,
            name,
            ack,
        })?
        .await
    }

    async fn free_layout(&mut self, arena: u64) -> Result<(), ModelError> {
        self.submit(move |ack| Command::FreeLayout { arena, ack })?
            .await
    }

    /// **写 arena 段**（2026-12-17）：段基址在服务端账上 ⇒ 客户端只给段内偏移。
    async fn write_seg(
        &mut self,
        arena: u64,
        seg: u32,
        off_bytes: usize,
        dtype: owl_iface::contract::Dtype,
        data: Vec<u8>,
    ) -> Result<(), ModelError> {
        let sid = STREAM_COMPUTE as u8;
        self.submit(move |ack| Command::WriteSeg {
            arena,
            seg,
            off_bytes,
            dtype,
            data,
            stream: sid,
            ack,
        })?
        .await
    }

    /// **记账式写段**（回执挂 `pending_writes`）：与 `write_bytes_on_queued`
    /// 同一条纪律 —— 同流 FIFO 已结构性保序，回执只用于“捞错误 + 归还码头”。
    fn write_seg_queued(
        &mut self,
        arena: u64,
        seg: u32,
        off_bytes: usize,
        dtype: owl_iface::contract::Dtype,
        data: Vec<u8>,
    ) -> impl std::future::Future<Output = Result<(), owl_iface::contract::ModelError>> + Send {
        let sid = STREAM_COMPUTE as u8;
        let fut = self.submit(move |ack| Command::WriteSeg {
            arena,
            seg,
            off_bytes,
            dtype,
            data,
            stream: sid,
            ack,
        });
        async move {
            let fut = fut?;
            self.pending_writes
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .push(Box::pin(async move { fut.await.map(|_| ()) }));
            Ok(())
        }
    }

    /// **批量写段**（2026-12-17）：一条命令 = 一个流回调（单写 19 条 ≈ +9ms/chunk）。
    fn write_segs_queued(
        &mut self,
        writes: &[owl_iface::contract_vocab::SegWrite],
    ) -> impl std::future::Future<Output = Result<(), owl_iface::contract::ModelError>> + Send {
        let writes = writes.to_vec();
        let sid = STREAM_COMPUTE as u8;
        let fut = self.submit(move |ack| Command::WriteSegs {
            writes,
            stream: sid,
            ack,
        });
        async move {
            let fut = fut?;
            self.pending_writes
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .push(Box::pin(async move { fut.await.map(|_| ()) }));
            Ok(())
        }
    }

    async fn memset_zero(&mut self, dst: &Bytes, len_bytes: usize) -> Result<(), ModelError> {
        let block = dst.id;
        self.submit(move |ack| Command::MemsetZero {
            block,
            offset_bytes: 0,
            len_bytes,
            ack,
        })?
        .await
    }

    async fn memset_zero_at(
        &mut self,
        dst: &Bytes,
        offset_bytes: usize,
        len_bytes: usize,
    ) -> Result<(), ModelError> {
        let block = dst.id;
        self.submit(move |ack| Command::MemsetZero {
            block,
            offset_bytes,
            len_bytes,
            ack,
        })?
        .await
    }

    /// 批量分块读:单命令 `DtohBatch`(一次往返;回执 = 按序拼接)
    async fn dtoh_batch(
        &mut self,
        pieces: &[(&Bytes, usize, usize)],
    ) -> Result<Vec<u8>, ModelError> {
        let pieces: Vec<(u64, usize, usize)> = pieces
            .iter()
            .map(|(b, off, len)| (b.id, *off, *len))
            .collect();
        self.submit(move |ack| Command::DtohBatch { pieces, ack })?
            .await
    }

    /// 批量分块写:单命令 `HtodChunks`(字节口径;一次往返,单 ack 保序)。
    ///
    /// **落 COMPUTE 流**(2026-10-17):与 trait 默认实现同口径(那里逐段走
    /// `upload_pinned_on(Compute)`;此前本覆写硬写 H2D = 两套规范)。语义面 =
    /// 搬入的内容随后就被计算读(参数面/存储搬回),同流 FIFO 即结构性有序。
    /// **零拷贝 H2D（借用直发）**：直接把 `src` 的地址交给服务端
    /// `memcpyHtoDAsync`，回执前同步流 ⇒ 返回时 `src` 已读完。CPU 零拷贝。
    async fn htod_borrowed(
        &mut self,
        block: &Bytes,
        offset_bytes: usize,
        src: &[u8],
    ) -> Result<(), ModelError> {
        let id = block.id;
        let host_ptr = src.as_ptr() as usize;
        let len_bytes = src.len();
        self.submit(move |ack| Command::HtodRaw {
            block: id,
            offset_bytes,
            host_ptr,
            len_bytes,
            stream: STREAM_COMPUTE as u8,
            sync: true,
            ack,
        })?
        .await
    }

    async fn host_register(&mut self, ptr: usize, bytes: usize) -> Result<(), ModelError> {
        self.submit(move |ack| Command::HostRegister { ptr, bytes, ack })?
            .await
    }

    async fn host_unregister(&mut self, ptr: usize) -> Result<(), ModelError> {
        self.submit(move |ack| Command::HostUnregister { ptr, ack })?
            .await
    }

    /// **零拷贝 H2D（不排空）**：只入队；调用方必须在此后某次 `sync` 之前
    /// 保持 `src` 有效。装载期把多段大拷贝排成一条流水用（每发省 ~100 ms）。
    async fn htod_borrowed_async(
        &mut self,
        block: &Bytes,
        offset_bytes: usize,
        src: &[u8],
    ) -> Result<(), ModelError> {
        let id = block.id;
        let host_ptr = src.as_ptr() as usize;
        let len_bytes = src.len();
        self.submit(move |ack| Command::HtodRaw {
            block: id,
            offset_bytes,
            host_ptr,
            len_bytes,
            stream: STREAM_COMPUTE as u8,
            sync: false,
            ack,
        })?
        .await
    }

    async fn htod_batch(&mut self, writes: &[(&Bytes, usize, &[u8])]) -> Result<(), ModelError> {
        let writes: Vec<(u64, usize, Vec<u8>)> = writes
            .iter()
            .map(|(b, off, data)| (b.id, *off, data.to_vec()))
            .collect();
        self.submit(move |ack| Command::HtodChunks {
            writes,
            stream: STREAM_COMPUTE as u8,
            ack,
        })?
        .await
    }

    /// **批量零拷贝 H2D（借用直发，不排空）**（2026-12-19）：单命令
    /// `HtodRawChunks`，服务端逐条 `memcpyHtoDAsync`。参见 trait 方法注。
    async fn htod_borrowed_batch(
        &mut self,
        writes: &[(&Bytes, usize, &[u8])],
    ) -> Result<(), ModelError> {
        self.htod_borrowed_batch_on(
            owl_iface::contract::UpStream::Compute,
            writes,
        )
        .await
    }

    /// **批量零拷贝 H2D（可选流）**：H2d 档只入队，调用方负责 `fence_streams`。
    async fn htod_borrowed_batch_on(
        &mut self,
        stream: owl_iface::contract::UpStream,
        writes: &[(&Bytes, usize, &[u8])],
    ) -> Result<(), ModelError> {
        if writes.is_empty() {
            return Ok(());
        }
        let rows: Vec<(u64, usize, usize, usize)> = writes
            .iter()
            .map(|(b, off, data)| (b.id, *off, data.as_ptr() as usize, data.len()))
            .collect();
        let sid = sid_of(stream);
        self.submit(move |ack| Command::HtodRawChunks {
            writes: rows,
            stream: sid,
            ack,
        })?
        .await
    }

    /// **swap 一条命令**(设计卷 §15):N 片一次提交、一次 ack
    /// (回执 = 原箱奉还的连接器;搬完即落定 —— out 回执含 `conn.put` 完成)。
    async fn swap(
        &mut self,
        dir: SwapDir,
        pieces: &[SwapPiece],
        conn: Box<dyn Connector + Send>,
    ) -> Result<Box<dyn Connector + Send>, ModelError> {
        let pieces = pieces.to_vec();
        self.submit(move |ack| Command::Swap {
            dir,
            pieces,
            conn,
            ack,
        })?
        .await
    }

    /// **分离式 swap**(2026-10-27):把命令投进信箱,回执句柄原样返回。
    ///
    /// 与 [`Self::swap`] **同一条命令、同一份语义**;唯一差别是不在这里
    /// await —— 回执 `Waiter` 是 `Send + 'static`,调用方可以搁到"GPU 正在
    /// 算下一个 chunk"的窗口里再 await(此处的搬运算例 1.1 s/次)。
    fn supports_swap_begin(&self) -> bool {
        true
    }

    fn swap_begin(
        &mut self,
        dir: SwapDir,
        pieces: &[SwapPiece],
        conn: Box<dyn Connector + Send>,
    ) -> Result<owl_iface::contract::SwapWaiter, ModelError> {
        let pieces = pieces.to_vec();
        let (ack, waiter): (Ack<_>, Waiter<_>) = Ack::pair();
        self.tx
            .send(Command::Swap {
                dir,
                pieces,
                conn,
                ack,
            })
            .map_err(|_| ModelError::ServerClosed)?;
        Ok(Box::pin(waiter))
    }

    async fn sm_count(&mut self) -> Result<usize, ModelError> {
        self.submit(move |ack| Command::DeviceSmCount { ack })?
            .await
    }

    /// **块账本投影**(调试面;默认 trait 口"不支持" ⇒ 这里给 GPU 实现)
    async fn block_ledger_dump(
        &mut self,
    ) -> Result<Vec<owl_iface::contract::BlockLedgerRow>, ModelError> {
        self.submit(move |ack| Command::BlockLedgerDump { ack })?
            .await
    }

    /// **设备池回收**(装载收尾;默认 trait 口"不支持" ⇒ 这里给 GPU 实现)
    async fn mem_pool_trim(&mut self) -> Result<u64, ModelError> {
        self.submit(move |ack| Command::MemPoolTrim { ack })?.await
    }

    async fn mem_pool_stats(&mut self) -> Result<(u64, u64, u64, u64), ModelError> {
        self.submit(move |ack| Command::MemPoolStats { ack })?.await
    }

    async fn mem_info(&mut self) -> Result<(u64, u64), ModelError> {
        self.submit(move |ack| Command::MemInfo { ack })?.await
    }

    /// **上传并计算**:一次 pinned 搬运 + 一次发射,序由 server 内部保证。
    /// (E2a:线格式/校验/负门在位;接线 = E2b —— 目前 server 侧响亮拒。)
    async fn upload_and_launch(
        &mut self,
        dst: &Bytes,
        chunks: Vec<owl_iface::contract::UpChunk>,
        msg: LaunchMsg,
    ) -> Result<Bytes, ModelError> {
        let dst = dst.clone();
        self.submit(move |ack| Command::UploadAndLaunch {
            dst,
            chunks,
            msg,
            ack,
        })?
        .await
    }

    /// **计算并回读**:一次发射 + 一次回读(`id` 必须是本 launch 的输出块;
    /// 该校验在 server 侧 = E2b)。
    async fn launch_and_harvest(
        &mut self,
        msg: LaunchMsg,
        id: u64,
        want_bytes: usize,
    ) -> Result<Vec<u8>, ModelError> {
        self.submit(move |ack| Command::LaunchAndHarvest {
            msg,
            id,
            want_bytes,
            ack,
        })?
        .await
    }
}
