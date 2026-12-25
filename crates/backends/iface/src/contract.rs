//! 契约面:对 server 的**能力期望 + 线格式**(前后端共同依赖的唯一权威)。
//!
//! 2026-09-25 自 owl-models 下沉(裁决:后端不依赖前端——owl-cuda 此前
//! 反向依赖 owl-models 取线格式,依赖方向倒挂)。现状:
//!
//! ```text
//! owl-iface::contract   ← 类型权威(Dtype/Shape/线格式/DeviceClient 契约)
//!      ↑            ↑
//! owl-models(前端)  owl-cuda(后端)
//!   张量语义层          哑执行器
//! ```
//!
//! 分工:
//! - 本模块只放**跨 crate 线格式与能力契约**——server 照此实现,
//!   上层照此调用;零张量语义(TensorOps/Op/Kernel 值归 owl-models);
//! - 错误分两族:HAL 池/相位族 = 本 crate [`crate::BackendError`];
//!   server 回执族 = 本模块 [`ModelError`]。

use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicI64, AtomicU64, Ordering};

// ============================================================================
// 显存账:每设备一份(2026-10-24 TP2 并行 boot)
// ============================================================================
//
// 旧实现是 `owl-shared::vram` 的进程级三元组(TOTAL/LIVE/FREE)。TP2 两 rank
// 并行 boot 时它们会互相覆盖/相加,池容量读到别的卡的数。这里把账做成**值**
// (`VramAccount` 由设备 server/client 共持),引擎 boot 只收 `VramSnapshot`。
//
// `owl-shared::vram` 仍保留旧函数作**诊断聚合镜像**;决策路径(池容量/预算/
// boot 基线)只许读本模块的 per-device 快照。

/// 单设备显存账(原子;server 的分配咽喉写,client/engine 读快照)。
#[derive(Debug, Default)]
pub struct VramAccount {
    total: AtomicU64,
    live: AtomicI64,
    free: AtomicU64,
}

/// 某一时刻的单设备显存快照(纯值;可跨线程传)。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VramSnapshot {
    pub total: u64,
    pub live: u64,
    pub free: u64,
}

impl VramAccount {
    pub const fn new() -> Self {
        Self {
            total: AtomicU64::new(0),
            live: AtomicI64::new(0),
            free: AtomicU64::new(0),
        }
    }

    pub fn total_set(&self, bytes: u64) {
        self.total.store(bytes, Ordering::Relaxed);
    }

    pub fn total_bytes(&self) -> u64 {
        self.total.load(Ordering::Relaxed)
    }

    pub fn live_add(&self, delta: i64) {
        self.live.fetch_add(delta, Ordering::Relaxed);
    }

    pub fn live_bytes(&self) -> u64 {
        self.live.load(Ordering::Relaxed).max(0) as u64
    }

    pub fn free_set(&self, bytes: u64) {
        self.free.store(bytes, Ordering::Relaxed);
    }

    pub fn free_bytes(&self) -> u64 {
        self.free.load(Ordering::Relaxed)
    }

    pub fn snapshot(&self) -> VramSnapshot {
        VramSnapshot {
            total: self.total_bytes(),
            live: self.live_bytes(),
            free: self.free_bytes(),
        }
    }
}

// ============================================================================
// 分配点宏:位置自动带入(`alloc!` / `htod!` 等五臂)
// ============================================================================
//
// **它解决什么**:全量记名要求每个分配点给名字。生产调用点的名字是**语义**
// (核名/层名/装载键名 —— 那才是 OOM 现场要看的"谁占着"),但**测试/探针/
// 例子**里没有语义可得:那些地方真需要的只是"这块是哪一处分配的"。
// 手写 `"文件名::函数#N.方法"` 一是不便,二是**行号会漂**(改一行就指错地方,
// 比没有名字更坏 —— 它会误导排障)。
//
// 宏在**调用点**展开 ⇒ `file!()`/`line!()`/`column!()` 由编译器填真实位置,
// 永远不会漂;名字 = `方法@相对路径:行:列`,天然唯一(无需编号)。
//
// **纪律**(与 §全量记名 同源;docs/arch/全量记名-与-OOM-dump.md §5):
// - 生产代码**仍写语义名**(核名/层名/键名)—— 位置名对"谁占着"没有信息量;
// - 本宏供**测试/探针/example** 使用(它们的诊断口径就是"哪一行");
// - 两条路都落进同一个 `BlockEntry.name`,口径不分裂。
/// 裸 client 的分配宏(**3 参**:位置名自动填)。名字原为 `alloc!`,
/// 2026-10-19 让位给 [`crate::alloc!`](DeviceHandle 形式,带 class/语义名/归属)——
/// 本宏改名 `client_alloc!`(调用点见 cuda 的 tests/probes)。
#[macro_export]
macro_rules! client_alloc {
    ($f:expr, $dtype:expr, $elems:expr) => {
        $f.alloc(
            $dtype,
            $elems,
            concat!("alloc@", file!(), ":", line!(), ":", column!()),
        )
    };
}
#[macro_export]
macro_rules! alloc_uninit {
    ($f:expr, $dtype:expr, $elems:expr) => {
        $f.alloc_uninit(
            $dtype,
            $elems,
            concat!("alloc_uninit@", file!(), ":", line!(), ":", column!()),
        )
    };
}
#[macro_export]
macro_rules! htod {
    ($f:expr, $dtype:expr, $shape:expr, $bytes:expr) => {
        $f.htod_async(
            $dtype,
            $shape,
            $bytes,
            concat!("htod@", file!(), ":", line!(), ":", column!()),
        )
    };
}
#[macro_export]
macro_rules! htod_f32 {
    ($f:expr, $shape:expr, $data:expr) => {
        $f.htod_f32(
            $shape,
            $data,
            concat!("htod_f32@", file!(), ":", line!(), ":", column!()),
        )
    };
}
#[macro_export]
macro_rules! alloc_pinned {
    ($f:expr, $bytes:expr) => {
        $f.alloc_pinned(
            $bytes,
            concat!("pin@", file!(), ":", line!(), ":", column!()),
        )
    };
}

// ============================================================================
// 标注词汇:Dtype + Shape(线格式的元数据维)
// —— 2026-10-29 反置:定义回到本 crate 的 `contract_vocab`(接口不依赖
//    实现);下面整体 re-export,`owl_iface::contract::X` 旧路径逐字不变。
// ============================================================================

pub use crate::contract_vocab::*;
// **设备命令面**(2026-10-21):SDK ↔ server 的唯一单位。见 [`crate::command`]。
pub use crate::command::{BatchOutcome, Command, Outcome};

// ============================================================================
// 错误面:server 回执族(词汇权威在 iface;后端必须能表达)
// ============================================================================

/// 边界错误:装载期(new)与执行期(interpret/to_host)的结构化报错。
#[derive(Debug, Clone)]
pub enum ModelError {
    // ---- 装载期(new;P 阶段)----
    /// 权重键缺失(vb 路径 + 键名;键名双约定问题的结构化出口)
    MissingKey { path: String, key: String },
    /// 形状不符(期望 vs 实际)
    ShapeMismatch {
        path: String,
        expected: Vec<usize>,
        got: Vec<usize>,
    },
    /// dtype 不符
    DtypeMismatch {
        path: String,
        expected: Dtype,
        got: Dtype,
    },

    // ---- 执行期(interpret/to_host;server 回执)----
    /// 池容量不足
    PoolExhausted {
        pool: String,
        needed: u64,
        available: u64,
    },
    /// 池块句柄死亡后被引用(令牌世代校验失败;哨兵①词汇)
    DeadBlock { id: u64 },
    /// 跨账本解析:块 id 被拿到别家账本解析(pitfall §27 撞号案;
    /// 把六步定位压成一行)
    CrossLedger { id: u64, owner: u32, reader: u32 },
    /// 捕获事务违约(空窗/窗内非法操作/审计不一致)
    CaptureViolation { detail: String },
    /// server 不可达/已关闭
    ServerClosed,
    /// **引擎内部状态不变量失守**(无活跃 turn / 会话账缺失 / 草稿池句柄缺席……)。
    ///
    /// 语义(2026-10-17 用户裁决):这类失守是**引擎状态机已经不一致**,
    /// 但**不许 panic** —— 用显式 `Result` 一路上抛到泵循环,由它
    /// ①打印 ②丢下该 turn ③`shutdown.graceful()`(释放卡锁 + 有序退出)。
    /// `is_fatal` = true(继续跑只会连环错值/泄漏)。
    EngineInvariant { what: String },
    /// 兜底(server 侧透传的结构化细节)
    Msg(String),
}

impl ModelError {
    /// **不可恢复?**(2026-10-16) —— 与"单个请求失败"分开:
    ///
    /// - `PoolExhausted`:池/显存**硬预算拒绝**或真耗尽 ⇒ 继续跑只会连环失败;
    /// - `ServerClosed`:设备 server 已关闭 ⇒ 引擎已无设备面。
    ///
    /// 服务面据此走**优雅关停**(释放卡锁 + 有序退出),而不是把错误塞回单个 turn。
    /// 其余变体(形状/键缺失/形状不符/兜底)`= 可归因到具体请求/装载,不致命。
    pub fn is_fatal(&self) -> bool {
        matches!(
            self,
            ModelError::PoolExhausted { .. }
                | ModelError::ServerClosed
                // 引擎状态不变量失守:状态机已不一致 ⇒ 与"硬预算拒发"同级处理
                | ModelError::EngineInvariant { .. }
        )
    }
}

impl std::fmt::Display for ModelError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ModelError::MissingKey { path, key } => write!(f, "MissingKey: {path}::{key}"),
            ModelError::ShapeMismatch {
                path,
                expected,
                got,
            } => {
                write!(f, "ShapeMismatch: {path} 期望 {expected:?} 实得 {got:?}")
            }
            ModelError::DtypeMismatch {
                path,
                expected,
                got,
            } => {
                write!(f, "DtypeMismatch: {path} 期望 {expected:?} 实得 {got:?}")
            }
            ModelError::PoolExhausted {
                pool,
                needed,
                available,
            } => {
                write!(f, "PoolExhausted: {pool} 需 {needed}B 余 {available}B")
            }
            ModelError::DeadBlock { id } => write!(f, "DeadBlock: {id}"),
            ModelError::CrossLedger { id, owner, reader } => {
                write!(
                    f,
                    "跨账本块: 块 id={id} 属 ledger {owner},被 ledger {reader} 解析"
                )
            }
            ModelError::CaptureViolation { detail } => write!(f, "CaptureViolation: {detail}"),
            ModelError::ServerClosed => write!(f, "ServerClosed"),
            ModelError::EngineInvariant { what } => {
                write!(f, "EngineInvariant: 引擎状态不变量失守 —— {what}")
            }
            ModelError::Msg(m) => write!(f, "{m}"),
        }
    }
}

impl std::error::Error for ModelError {}

// ============================================================================
// 线格式:发射消息 + 池块句柄
// ============================================================================

/// pinned 主机缓冲(DMA 源;流式装载租约的统一视图)。
/// **字节口径**(2026-09-26 f16 基线尾批:装载流水恢复)—— 租约不绑
/// 元素位宽,f16/f32 装载路径同一条流水;位宽语义归数据源写入侧。
pub trait PinnedRegion: Send {
    fn slice_bytes_mut(&mut self) -> &mut [u8];
    fn as_bytes(&self) -> &[u8];
}

/// 堆实现(无 pinned 能力的后端;拷贝语义同旧路径)
pub struct HeapRegion(pub Vec<u8>);

impl PinnedRegion for HeapRegion {
    fn slice_bytes_mut(&mut self) -> &mut [u8] {
        &mut self.0
    }
    fn as_bytes(&self) -> &[u8] {
        &self.0
    }
}

// ============================================================================
// 能力契约:DeviceClient(五原语 + 图三原语;全异步)
// ============================================================================

///
/// 设备客户端能力契约(server 照此实现;客户端照此调用)。
///
/// 流语义:server 按业界三流模型固定路由(H2D/COMPUTE/D2H,客户端不可
/// 自创也不可见;多并发靠算子维 batching,不靠多流)——
/// htod→H2D,launch/alloc/graph→COMPUTE,dtoh→D2H,sync 排空全部。
/// 流内保序(依赖维),流间并发(传输/计算重叠维)。
///
/// **顺序语义**(2026-09-26 塔零案定谳后成文;此前 dtoh 跨流读序未定义):
/// - 三流之间**无隐式依赖**。跨流读写序由两个且仅两个途径建立:
///   ① 数据搬运命令的**回执时序**(H2D 族回执即落地;dtoh 回执即读毕);
///   ② 显式 [`DeviceClient::sync`] 栅栏。
/// - **dtoh = 读语义**:issue 相排空 COMPUTE(处理本命令时,该流此前
///   提交的全部 kernel 落定),随后 D2H 异步拷贝 —— 回执时 host 拿到的
///   是块在**全部先前已回执命令**之后的值。无序拷贝(收割与独立计算
///   重叠)列为将来显式 opt-in 原语,今日无需求不立项。
/// - **launch 只同流保序**:kernel×kernel 先后(同流)硬件保证;
///   kernel 与数据搬运的先后必须经上述 ①② 建立 —— 客户端顺序 await
///   纪律下自动成立(每个回执都是时序锚);流水线姿势(发后不等回执)
///   不在保序范围,将来需要时加显式 event 边(挂账)。
/// - H2D 族(htod/HtodChunk/UploadPinned)2026-09-26 已核:ack 全部走
///   finish 回调 —— **回执即数据落地**,后续 launch 跨流读安全。
///
/// **回执语义分级**(Future resolve 时机):
/// - `alloc` / `launch`:Ok = 提交成功 + 账房登记(fire-and-forget;
///   数据正确性由同流保序保证,GPU 侧错误 sticky 延迟暴露,在下次
///   `dtoh`/`sync` 收割)
/// - `htod` / `dtoh`:Ok = GPU 真完成(pinned 码头生命周期/数据收割
///   要求真实完成点;完成通知走 host 回调 cuLaunchHostFunc)
/// - `sync`:栅栏,三条流此前全部工作落定(全设备语义屏障) **块账本一行**(调试投影;`GET /debug/blocks`)。
///
/// 为什么需要它:地址复用/区间重叠是"跨流 UAF"与"写丢失"类缺陷的**唯一钥匙**
/// (仓内 2026-10-08 E5 跨流回收律 / 2026-10-03 FI 表渐进腐败案都栽在这里)。
/// 发射账(`owl_cuda::trace`)给的是"每次命令的块 id + 地址";本投影给的是
/// **当前账本的权威快照**(id → 地址区间/字节/dtype)⇒ 可直接判
/// 「同 id 两地址」与「两活块区间相交」。
#[derive(Debug, Clone)]
pub struct BlockLedgerRow {
    pub id: u64,
    /// 账长(字节口径;块账本形态为字节,故不带 dtype)
    pub bytes: usize,
    /// 设备地址(解析当刻)
    pub addr: u64,
    /// 所属账本(actor 序号)
    pub ledger: u32,
    /// **分配点点名**(服务端账房自带的 `BlockEntry.name`;2026-10-20 加入)。
    /// 用途:对账时直接看"这些**不在账本里**的块是谁分配的"(§79 的追查面)——
    /// 没有它,`recon.only_block` 只能给 id,还得再拼发射账。
    pub name: String,
}

/// **复合命令 `UploadAndLaunch` 的一块搬运**(字节口径;租约所有权随命令
/// 移入,server 在 DMA 完成后归还 pinned 池)。
/// 定为契约面类型:既是线格式,也是 [`DeviceClient`] 复合口的参数。
pub struct UpChunk {
    pub offset_bytes: usize,
    pub len_bytes: usize,
    pub lease: Box<dyn PinnedRegion + Send>,
}

// ============================================================================
// 状态存储的交换面(设计卷 §15;iface 声明 / store 实现 / server 使用)
// ============================================================================

/// 连接器侧的一块存储槽(store 分配号;server 只按号读写)。
///
/// **层级知识留在 store**:RAM / 磁盘 / NVMe-oF 的差别不外泄给 server ——
/// server 是唯一持裸指针的一层(裁决⑫),只负责"把字节从这里搬到那里",
/// "那里是什么"由 [`Connector`] 决定。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ConnSlot(pub u64);

/// 交换方向。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SwapDir {
    /// 设备 → 连接器(换出/下沉)。
    Out,
    /// 连接器 → 设备(换回/回灌)。
    In,
}

/// **交换的一片**。
///
/// 一个逻辑块 = 每层片段各一片(0.8B 12 片 / 27B 32 片):设备上块是**分层**
/// 存储的,一层一片;而连接器侧一个逻辑块占**一个槽**(连续 `slot_bytes`),
/// 故两侧偏移各说各话(`dev_off` vs `conn_off`)。
#[derive(Clone, Copy, Debug)]
pub struct SwapPiece {
    /// 设备块句柄 id(server 解析地址;沿用 `dtoh_at` 的"只取 id"口径)。
    pub block: u64,
    /// 设备块内字节偏移(= 槽 × 每页字节)。
    pub dev_off: usize,
    /// 连接器槽内字节偏移(该层片段在逻辑块内的起点)。
    pub conn_off: usize,
    /// 字节长度(= 该层每页字节)。
    pub len: usize,
    /// 本片所属逻辑块的连接器槽。
    pub slot: ConnSlot,
}

/// **交换的"另一端"**(RAM / 磁盘 / …)—— 实现者是 store,使用者是 server。
///
/// 契约:
/// - `put`/`get` 只谈**槽号 + 槽内偏移 + 字节**,不得假设设备侧布局;
/// - 错误**响亮**(不许静默丢片:片错了 = 该逻辑块内容错,必须上抛让
///   调用方回滚账);
/// - 实现必须 `Send`(随命令在命令线程与本层之间转移,单主零锁)。
pub trait Connector: Send + 'static {
    /// 写入一片(server 已从设备侧拷出 `bytes`;out 语义 = 落定)。
    fn put(&mut self, slot: ConnSlot, off: usize, bytes: &[u8]) -> Result<(), ModelError>;
    /// 读出一片(server 随后上传到设备)。
    fn get(&self, slot: ConnSlot, off: usize, out: &mut [u8]) -> Result<(), ModelError>;
    /// 层名(诊断/报告面:`ram` / `disk` / …)。
    fn tier_name(&self) -> &'static str;
    /// **解箱取回**(单主语义的回收口):命令回执把 connector 原箱奉还,
    /// 调用方据此 `downcast` 回自己的具体类型(每块只是移动一个 `Vec`,零拷贝)。
    ///
    /// 实现侧写一行 `fn unbox(self: Box<Self>) -> Box<dyn Any + Send> { self }`
    /// (不能给默认实现:trait object 上 `Self` 无尺寸,默认体的 coercion 编不过;
    /// 具体实现里 `Self: Sized` 恒成立)。
    fn unbox(self: Box<Self>) -> Box<dyn std::any::Any + Send>;
}

/// **落点流**（两档；见 [`DeviceClient::write_block_f32_on`]）。
///
/// # 跨流依赖律（硬律；违约由 server **自动补齐**或**响亮拒**，见 §律文）
///
/// 流内 = CUDA FIFO 保序；**流间 = 并发，零隐式依赖**。上传与消费之间
/// 只有两种合法形态：
///
/// 1. **同流**（推荐，参数面）：`htod_on(Compute)` / `upload_pinned_on(Compute, …)`
///    ⇒ 消费核与搬运同流，硬件 FIFO 给出"写完才算"，**零事件零栅栏**；
/// 2. **跨流 + 显式序**：落 H2d 批量面（大批量装载的唯一理由）后，
///    消费前必须 [`DeviceClient::fence_streams`]`(UpStream::H2d)`，
///    或依赖 server 的**自动序**（见下）——但自动序不是"可以不写"的理由，
///    它是**兜底**：捕获窗、跨 rank 面等无法插事件处会**响亮拒**。
///
/// # 命名律（用户裁决 2026-12-18；**比任何文档都硬**）
///
/// **名字必须写出落点流的序语义**，因为"忘记建序"这个错误在代码里看不出来：
///
/// | 落点 | 命名 | 例 |
/// |---|---|---|
/// | **COMPUTE（主链）** | **不带后缀** | `write_block_f32` |
/// | **H2D 家族（同内容两落点）** | **两档都带后缀** | `htod_sync`/`htod_async` · `upload_pinned_sync`/`upload_pinned_async` |
/// | **其余非 COMPUTE（AUX/…）** | **带 `_async`** | `upload_pinned_async` |
///
/// * **H2D 家族是唯一带 `_sync` 的**（用户裁决 2026-12-18）：旧名 `htod` 只说
///   方向、不说序，而 H2D 恰好是另一条流的名字 —— 名字在骗人 ⇒ 拆成
///   `htod_sync`（主流 COMPUTE）；**旧的 `htod` 语义整体 = `htod_async`
///   （H2d 异步），老调用点一律改名过去、行为不变**。
/// * **见到 `_sync` = 主流**（与消费同流、结构上不可能错）；
///   **见到 `_async` = 必须自己建序**（[`DeviceClient::fence_streams`]）。
/// * 其余主流口**不带后缀**（`write_block_f32` 等）——主流即同步语义；
/// * **不留裸名、不写别名**（用户裁决 2026-12-18）：旧 `upload_pinned`/`htod`
///   的语义都是异步 ⇒ 它们叫 `*_async`；`*_sync` 是**新档**（同名不同义 = 两套
///   规范，禁）。后端**只实现 `*_on(stream, …)`** 这一个实体，两档命名由
///   trait 默认给出 —— 一模一样的东西不留两个实现。
/// * 显式选流的底层口（`htod_on`/`upload_pinned_on`/`write_*_on`）保留，
///   但**不是**首选写法。改名**不改语义**：老调用点全部落到 `_async` 档。
///
/// # 为什么不靠"提醒"而靠改名
///
/// 同一条竞态在本仓出现过三次（见 `docs/devlog/dev/stream-order-law-2026-12-18.md`），
/// 每次都是"调用点看着没问题"：`upload_pinned(...).await?; launch(...)` —— 名字
/// 里没有半个字提示"这是另一条流"。改名后同一行变成
/// `upload_pinned_async(...).await?;`（**必须** fence）或
/// `upload_pinned(...)`（同流、什么都不用做），错误在**读代码时**就露出来。
///
/// # 为什么会写这条律（2026-12-18 定谳）
///
/// H2d 面的 `.await` 只保证**已入队**，不保证落地。历史上
/// `formats/load.rs` 在 H2d 分段上传后立刻在 COMPUTE 流发 i8 量化核
/// ⇒ 尾部分段未落地 ⇒ **词表尾部（含 `<|im_end|>`）被量化成 0**（`s=1.0`）
/// ⇒ 某些 boot 里模型永远停不下来。这类"跨流 RAW"在本仓出过一次又一次，
/// 所以从 API 面收口：**server 会为"读过 H2d 写入块"的命令自动插事件等待**；
/// 捕获期插不进事件 ⇒ 直接拒，绝不静默。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum UpStream {
    /// H2D 流：批量面（装载/换页/材料）。**跨流 ⇒ 消费方必须有事件序**
    /// （或由 server 自动序兜底；捕获期不允许）。
    #[default]
    H2d,
    /// COMPUTE 流：**参数面**（图输入槽/小表）—— 与消费它的发射同流 FIFO。
    Compute,
}

/// **FI plan 表同步的几何规格**(W3;纯数据 —— 表同步本身是族虚拟算子
/// `flashinfer_fi_plan_sync`,不走设备能力契约)。
///
/// 为什么要它:FI 核进捕获图后,**回放期不再经过 FI 的宿主处理器** ⇒ 那张
/// 调度表(`int_ws`)没人刷。而 split 档的表必须与**当步真实 ctx** 对应
/// (运行期 `num_kv_chunks = ceil_div(kv_len, chunk_size)` 与表里的
/// `o_indptr/merge_indptr` 不同步 ⇒ partial 行 stride 错;实测症状 = 输出
/// 64 个空 token)。⇒ 引擎在每次图 launch **之前**显式请求一次刷新
/// (同一 COMPUTE 流 ⇒ FIFO 有序)。
///
/// **批化(2026-11-27 M2b)**:`b > 1` 时 plan 覆盖 `b` 条序列,逐序列的
/// `(q 行数, KV 页数)` 走 [`FiPlanSpec::seqs`]。FI 的核本来就收
/// `qo_indptr[B+1]`/`kv_indptr[B+1]`/`batch_size`(见 `owl_fi_attention.cu`
/// 的 `owl_fi_prefill_plan_impl`),窄的只是 owl 侧的这条消息。
#[derive(Clone, Copy, Debug)]
pub struct FiPlanSpec {
    /// 本轮 q 行数(**全部序列之和**;decode = 1;prefill 桶 = 桶 t)
    pub t: usize,
    /// 本轮 KV 总长(plan 键的 ctx 维)。`b == 1` 时它是页数的唯一来源;
    /// `b > 1` 时页数由 [`FiPlanSpec::seqs`] 权威给出,本字段只进键/日志。
    pub ctx_total: usize,
    pub hq: usize,
    pub hkv: usize,
    pub hd: usize,
    pub page: usize,
    /// **滑窗**(−1 = 关;≥ 0 = 可见 token 数 − 1)。
    ///
    /// 上游 `scheduler.cuh` 用它把 `effective_kv_len` 夹到
    /// `min(window_left + cta_tile_q, kv_len)` ⇒ 瓦片数/merge 表随窗口变,
    /// 因此它同时进 plan 键与 run 参数(两处必须同源)。
    pub window_left: i32,
    /// 序列数(≥ 1)
    pub b: usize,
    /// 逐序列 `(q 行数, KV 页数)`;下标 `< b` 有效,其余必须为 0
    /// (不静默容忍脏尾 —— 发送侧负责清零,接收侧负责校验)。
    pub seqs: [(u32, u32); FI_PLAN_MAX_BATCH],
}

/// FI plan 消息能表达的最大序列数(与 `[runtime] max_batch` 的装配门上界同值:
/// `max_batch > 8` 在 boot 期响亮拒,见 `boot_knobs_check`)。
pub const FI_PLAN_MAX_BATCH: usize = 8;

impl FiPlanSpec {
    /// 单序列规格(**唯一**的单序列构造口:页数 = `ceil(ctx/page)`,与
    /// 引擎写进 `fi_indptr` 的口径逐字同源)。
    #[allow(clippy::too_many_arguments)]
    pub fn single(
        t: usize,
        ctx_total: usize,
        hq: usize,
        hkv: usize,
        hd: usize,
        page: usize,
        window_left: i32,
    ) -> Self {
        let mut seqs = [(0u32, 0u32); FI_PLAN_MAX_BATCH];
        seqs[0] = (t as u32, ctx_total.div_ceil(page.max(1)).max(1) as u32);
        Self {
            t,
            ctx_total,
            hq,
            hkv,
            hd,
            page,
            window_left,
            b: 1,
            seqs,
        }
    }

    /// 有效序列切片(`&seqs[..b]`)
    pub fn seq_slice(&self) -> &[(u32, u32)] {
        &self.seqs[..self.b.min(FI_PLAN_MAX_BATCH)]
    }
}

/// **分离式 swap 的回执句柄**(2026-10-27)。
///
/// `await` 即得"原箱奉还"的 connector;`Err` = 整条 swap 失败 —— 与
/// [`DeviceClient::swap`] 的成败语义**逐字相同**,唯一差别是提交与等待解耦。
pub type SwapWaiter =
    Pin<Box<dyn Future<Output = Result<Box<dyn Connector + Send>, ModelError>> + Send>>;

pub trait DeviceClient: Send {
    /// **本设备显存快照**(boot/预算决策的唯一读数;2026-10-24)。
    ///
    /// 默认 = 零值(CPU/mock/旧手工 face;引擎把它当“治理禁用”)。
    /// GPU 后端的 `GpuServer` 与 `GpuClient` 共持同一份 [`VramAccount`],
    /// 因此这里读到的是**本卡**的 total/free/live,不混入 TP 对端。
    fn vram_snapshot(&self) -> VramSnapshot {
        VramSnapshot::default()
    }

    // ── 命令面(SDK ↔ server 的唯一执行入口;2026-10-21)────────────────
    //
    // **命令族只实现这两条**(能力自述/非核心命令另算);具名方法(alloc/launch/htod/…)是**缺省糖**,
    // 内部构造 [`Command`] 调 `exec` —— 单一真源,调用点零改动。
    //
    // - `exec`:单条命令;`Ok` 的时机由后端语义决定(launch/alloc = 提交成功;
    //   htod/dtoh/sync = 真实完成 —— 与旧契约逐条对齐);
    // - `exec_batch`:**一条信箱消息**把整批交给后端(省掉逐条线程间往返),
    //   `BatchOutcome.outcomes` 与投递顺序严格对应,失败不回滚已投递部分。
    //   CPU/mock 面没有往返可省,逐条即序(segments = N)是合法实现。
    fn exec(&mut self, cmd: Command) -> impl Future<Output = Result<Outcome, ModelError>> + Send;

    /// **批量执行**(原生批:后端看见整批;判据 = `segments` 与往返次数下降)。
    fn exec_batch(
        &mut self,
        cmds: Vec<Command>,
    ) -> impl Future<Output = Result<BatchOutcome, ModelError>> + Send;

    // ── 累积批:`queue` / `flush`(2026-10-21 用户裁决)──────────────────
    //
    // 为什么还要这一对:`exec_batch(Vec)` 要求调用点**先把命令攒成一个 Vec**
    // —— 而解释器逐节点发射的数据流里没有这个 Vec(命令夹在递归深处)。
    // `queue` 把追加点下放到每一处调用点,`flush` 在作用域收尾一次提交 ⇒
    // 具名调用可以**一处一处**地改成批,不必整段重写。
    //
    // 纪律(三条,都是显式的):
    // - `queue` **不碰信箱、不产生往返**,返回批内下标(0 基)——
    //   结果在 `flush()` 的 `outcomes[i]` 里(需要结果的命令不许"用完就丢");
    // - **队列非空时 `exec` / `exec_batch` 响亮拒**(先 flush)——
    //   不隐式多跑一次往返,也不隐式改变顺序承诺;
    // - `flush` = 一条信箱消息(GPU)/ 逐条即序(CPU);**空队列 = 零往返空回执**。

    /// 追加一条命令到本句柄的**待提交批**(不入信箱、不等待)。
    /// 返回批内下标:结果见 [`DeviceClient::flush`] 回执的 `outcomes[i]`。
    fn queue(&mut self, cmd: Command) -> Result<usize, ModelError>;

    /// 提交并等待本批(空批 = 零往返)。
    fn flush(&mut self) -> impl Future<Output = Result<BatchOutcome, ModelError>> + Send;

    // ── 归属/类别上下文(账本面;2026-10-19 步 3)────────────────────────
    //
    // 为什么在契约上:引擎内核按 `D: DeviceClient` 泛型写(N1/N4/N5 节点要设上下文,
    // 装载相位要给"权重"类),而**账本归属**只有装了账本的 face 才有意义。
    // 缺省 = **空实现**(无账本 ⇒ 无归属可谈 —— 不是静默失败);`DeviceHandle` 覆写
    // 为真设置。三条语义:`set_owner` = 生命周期节点(N1/N4/N5);`set_class` = 相位
    // (装载/池/执行);`scoped_ctx` = 相位 RAII(出作用域自动还原)。

    /// **分配账本按名快照**（OOM 排障 / 显存账闭合审计用）。
    ///
    /// 语义 = "此刻活着的设备块，按分配名聚合的字节数"（降序）。缺省 `None`
    /// = 本后端没有账本（CPU/mock）——前端的闭合审计据此退回"只报差额"。
    /// **纯读**：不改块账、不碰设备。
    fn alloc_census_report(&self, _top: usize) -> impl Future<Output = Option<String>> + Send {
        async { None }
    }

    /// **归属上下文**(谁持有:turn/session/cache/system)。
    fn set_owner(&self, _o: crate::handle::Owner) {}

    /// **类别上下文**(哪类资产:权重/图/池/临时/…)。
    fn set_class(&self, _c: crate::handle::AssetClass) {}

    /// **作用域化上下文**(RAII:出作用域自动还原;缺省 = 空作用域)。
    fn scoped_ctx(
        &self,
        _o: crate::handle::Owner,
        _c: crate::handle::AssetClass,
    ) -> crate::handle::CtxScope {
        crate::handle::CtxScope::noop()
    }

    /// **GPU 默认池缓存 trim**:把 `cudaMallocAsync` 已 free 的缓存页**真还驱动**,
    /// 返回释放字节数。缺省 `0` = 无池面(裸 face/mock)。
    ///
    /// store 不再持有临时块复用池;块复用与 trim 的唯一归属 = GPU server。
    fn drain_temp_pool(&mut self) -> impl Future<Output = usize> + Send {
        async { 0 }
    }

    /// **记账诊断三元组** `(hook_fail, window_unclosed, 窗内未归还块数)` —— 报告面用。
    /// 无账本的裸 face ⇒ 全 0(**真值**:没有账可失,也没有图窗簿记)。
    fn ledger_probe(&self) -> (u64, u64, usize) {
        (0, 0, 0)
    }

    /// 执行环境提供(硬件感知;None = 无 GPU 环境,语义调用结构化拒绝)。
    /// 感知发生在引擎/boot 侧(实现者可缓存);kernels/解释器零探测
    /// (被动律)。page 项由解释器从页策略单源补齐,实现者可置 0。
    fn op_env(&self) -> Option<OpEnv> {
        None
    }

    /// 能力自述:能否发射设备侧 kernel(Launch / DeviceRearrange 装载臂)。
    /// 默认 false(纯 host face);GPU 后端覆写 true。装载域 repack
    /// 路径裁决([`crate::module::RepackPath::resolve`] 在 models 侧)的
    /// 能力否决项由此驱动:false 时量化键自动回退 CPU 打包,无需 env。
    fn device_kernels(&self) -> bool {
        false
    }

    /// 图捕获开始:进入捕获模式(此后 Launch 进图;
    /// Alloc 从捕获 slab 切块,零 cudaMalloc)。护栏:
    /// - 不可嵌套/并发捕获;捕获期 Htod/Dtoh/Sync/GraphLaunch 拒绝
    /// - 数据须在图外先物化(Block 叶子)—— warmup 契约:先 eager 跑
    ///   同一声明树,验证逻辑正确后再捕获
    fn graph_begin(&mut self) -> impl Future<Output = Result<(), ModelError>> + Send {
        async {
            self.exec(Command::GraphBegin)
                .await?
                .into_done("graph_begin")
        }
    }
    /// 图捕获结束:实例化并登记,返回图 id(空捕获窗拒绝 —— 发射数须 > 0)
    fn graph_end(&mut self) -> impl Future<Output = Result<GraphId, ModelError>> + Send {
        async { self.exec(Command::GraphEnd).await?.into_graph("graph_end") }
    }
    /// 图重放(流序异步提交;写入捕获时的同一批池块 —— 块只增不减,
    /// 指针稳定,由 server 账房保证)
    fn graph_launch(
        &mut self,
        graph: GraphId,
    ) -> impl Future<Output = Result<(), ModelError>> + Send {
        async move {
            self.exec(Command::GraphLaunch { graph })
                .await?
                .into_done("graph_launch")
        }
    }
    /// **捕获窗作废**(窗内出错/空窗的收尾):退出捕获态 + 销毁半成品图 +
    /// **窗内自产块整批作废**(slab 随之释放)。
    ///
    /// 为什么必须有:`GraphPlan` 的捕获窗一旦出错(声明违约/launch 失败/
    /// slab 耗尽),窗内已切出的块就处于"无图可回放但已在账房"的孤儿态 ⇒
    /// 不做 abort 则**整条 slab 钉到进程结束**(最坏 GB 级,见设计 §4.3c)。
    /// 缺省实现 = `Command::GraphAbort`(后端自知"窗内自产块去哪了";
    /// 无捕获能力的 face 由自己的 `exec` 响亮拒)。
    fn graph_abort(&mut self) -> impl Future<Output = Result<(), ModelError>> + Send {
        async {
            self.exec(Command::GraphAbort)
                .await?
                .into_done("graph_abort")
        }
    }
    /// **销毁已登记图**(单图退休:LRU 驱逐 / plan `close()` 的底层)。
    /// 语义 = 排空回放 → 解除本图块租约 → 本图 slab 块移出账房。
    /// 缺省实现 = `Command::GraphDestroy`(未知图 id 由后端定:响亮的
    /// `Err` 或幂等 —— 两条语义**都不是静默**)
    fn graph_destroy(
        &mut self,
        graph: GraphId,
    ) -> impl Future<Output = Result<(), ModelError>> + Send {
        async move {
            self.exec(Command::GraphDestroy { graph })
                .await?
                .into_done("graph_destroy")
        }
    }
    /// 清零分配:块登记 + COMPUTE 流序 memset 入队(异步;捕获期 slab
    /// 切块同款清零,Op::Zeros 语义的设备侧保证)。f16 基线(2026-09-26):
    /// dtype + elems 双参,字节宽由客户端按 size_bytes 换算 —— 传输面
    /// 不再假设 4 字节元素(旧 alloc(n_bytes)/4 在 f16 下静默减半,雷已拆)。
    /// 返回 Bytes.len = **元素数**口径(C1 断言/账本不变)。
    ///
    /// **`name` = 分配点点名(必填;全量记名,2026-10-16)**:核名/层名/
    /// 装载键名 —— 传"谁要这块"的**语义名**,不传尺寸/相位(那些账上有)。
    /// 为什么必填不默认:OOM dump 的"按名清单"(块账房按名聚合)就是
    /// 靠它;默认值会让漏报静默(空名块在 dump 里单独计 "未命名!",
    /// 那是漏网信号,不是合法状态)。
    fn alloc(
        &mut self,
        dtype: Dtype,
        elems: usize,
        name: &str,
    ) -> impl Future<Output = Result<Bytes, ModelError>> + Send {
        async move {
            self.exec(Command::Alloc {
                dtype,
                elems,
                zero: true,
                name: name.to_string(),
            })
            .await?
            .into_buf("alloc")
        }
    }

    /// 未初始化分配(S1,2026-09-30):scratch 输出块 = 随后 kernel
    /// **全量覆写**,不需要零化。GPU 后端覆写为无 memset 分配 ——
    /// 捕获窗内不烙 memset 节点(S1 实测定谳:decode 图 1207 memset
    /// 节点 = launch 税 + ~2ms GPU 时间双税),图外免流序清零。
    /// 默认 = `Command::Alloc { zero: false }`(**与 `alloc` 共用一条命令**,
    /// 差别只在 zero 位 —— 不再"委托 alloc 再静默多烙 memset")。
    /// **契约**:调用方保证 kernel 全量覆写后才读;Zeros 语义走
    /// [`DeviceClient::alloc`](零化)。
    fn alloc_uninit(
        &mut self,
        dtype: Dtype,
        elems: usize,
        name: &str,
    ) -> impl Future<Output = Result<Bytes, ModelError>> + Send {
        async move {
            self.exec(Command::Alloc {
                dtype,
                elems,
                zero: false,
                name: name.to_string(),
            })
            .await?
            .into_buf("alloc_uninit")
        }
    }
    /// host 数据入块，**主流（COMPUTE）**—— **新档**；旧的 `htod` 语义整体
    /// 平移到了 [`Self::htod_async`]（H2d 异步），老调用点行为不变。
    ///
    /// 落 COMPUTE = 与消费它的发射**同流 FIFO** ⇒ 「写完才算」由硬件给出，
    /// 跨流竞态在结构上不存在（装载期/参数面/图输入槽一律用本口）。
    /// **名字带 `_sync` 是刻意的**：它属于 H2D 家族（`htod_sync`/`htod_async`），
    /// 两档都带后缀 ⇒ 一眼能分出「这是同步那档、不可能错」。
    /// `name` 同 [`DeviceClient::alloc`]（htod 落地也是一次块出生）。
    fn htod_sync(
        &mut self,
        dtype: Dtype,
        shape: &Shape,
        src: &[u8],
        name: &str,
    ) -> impl Future<Output = Result<Bytes, ModelError>> + Send {
        self.htod_on(UpStream::Compute, dtype, shape, src, name)
    }

    /// host 数据入块，**异步（H2d 批量面）**：只保证**已入队**，消费前必须
    /// [`Self::fence_streams`]`(UpStream::H2d)`（或有 server 自动序兜底）。
    ///
    /// **命名律（2026-12-18，用户裁决）**：
    /// * 走 **COMPUTE 主链**的口 = **不带后缀**（`htod` / `upload_pinned`），
    ///   拿起来就能用、不可能错；
    /// * **凡不在 COMPUTE 流上的写/搬运口一律加 `_async`**（`htod_async` /
    ///   `upload_pinned_async`）—— 名字本身就是"这里要自己建序"的告示；
    /// * **只有 H2D 这一类**额外提供显式对 [`Self::h2d_sync`] / [`Self::h2d_async`]
    ///   —— 它是唯一"同内容、两落点"的家族，名字里带 `h2d` 最不容易看错；
    /// * 其它口不加 `_sync` 后缀（主流即同步语义，默认就是对的）。
    fn htod_async(
        &mut self,
        dtype: Dtype,
        shape: &Shape,
        src: &[u8],
        name: &str,
    ) -> impl Future<Output = Result<Bytes, ModelError>> + Send {
        self.htod_on(UpStream::H2d, dtype, shape, src, name)
    }

    /// **带流选择的整块上传**(2026-10-17):参数面(解释器 `from_host` 叶子 ——
    /// 小张量、马上被发射消费)走 [`UpStream::Compute`] ⇒ 同流 FIFO 天然有序;
    /// 默认 = `Command::Htod { stream, .. }` —— **流选择是命令字段**,
    /// 不会再退化到 H2D(旧的"缺省退化"陷阱已在命令面消灭)。
    fn htod_on(
        &mut self,
        stream: UpStream,
        dtype: Dtype,
        shape: &Shape,
        src: &[u8],
        name: &str,
    ) -> impl Future<Output = Result<Bytes, ModelError>> + Send {
        let (shape, src, name) = (shape.clone(), src.to_vec(), name.to_string());
        async move {
            // **dtype/字节交叉校验**(2026-10-15 审查补;命令面收口后仍是唯一咽喉):
            // 调用方传错 dtype(如 U32 打包权重)时 `Bytes.len` 语义会错而**无声**。
            // 不拒非 F16(U32 是合法用法),只要求 src 字节 ≥ 元素×位宽。
            let elems: usize = shape.iter().product();
            let want = elems.checked_mul(dtype.size_bytes()).ok_or_else(|| {
                ModelError::Msg(format!("htod: elems({elems})×dtype({dtype:?}) 溢出"))
            })?;
            if src.len() < want {
                return Err(ModelError::Msg(format!(
                    "htod: src {}B < elems({elems})×dtype({dtype:?})={want}B —— dtype/shape 与字节数不一致",
                    src.len()
                )));
            }
            self.exec(Command::Htod {
                dtype,
                shape,
                src,
                stream,
                name,
            })
            .await?
            .into_buf("htod")
        }
    }

    /// 块读出(**读语义**,2026-09-26 成文):issue 相排空 COMPUTE 后
    /// D2H 异步拷贝 —— 回执时 out = 块在全部先前已回执命令之后的值。
    /// 与 [`DeviceClient::sync`] 的分工:本命令为读数据;sync 为不读
    /// 数据的显式栅栏(计时/步边界/捕获前净空)
    fn dtoh(
        &mut self,
        b: &Bytes,
        out: &mut [u8],
    ) -> impl Future<Output = Result<(), ModelError>> + Send {
        let (id, want) = (b.id, out.len());
        async move {
            let bytes = self
                .exec(Command::Dtoh {
                    id,
                    off_bytes: 0,
                    want_bytes: want,
                })
                .await?
                .into_bytes("dtoh")?;
            if bytes.len() != want {
                return Err(ModelError::Msg(format!(
                    "dtoh: 回执 {}B != 请求 {want}B",
                    bytes.len()
                )));
            }
            out.copy_from_slice(&bytes);
            Ok(())
        }
    }
    /// **带偏移的设备→主机读**(状态存储的搬出面,2026-10-16):
    /// `dtoh` 只能读块前缀,而"逻辑块 = 层缓冲内的一个页"必须按**槽偏移**读
    /// (`off_bytes = slot × 每页字节`)⇒ 补这条。语义与 [`DeviceClient::dtoh`]
    /// 同(读语义:回执时 out = 块在全部先前已回执命令之后的那一段)。
    ///
    /// 默认 = `Command::Dtoh { off_bytes, .. }`(与 `dtoh` 共用一条命令 ——
    /// 偏移是命令字段;`off_bytes = 0` 与 `dtoh` 逐字等价)。
    /// 批面(`DtohBatch`,一次命令搬一个块的全部层片段)是它的下一步 —— 见
    /// `docs/arch/store-状态存储-设计与迁移.md` §10.3 推论 B。
    fn dtoh_at(
        &mut self,
        b: &Bytes,
        off_bytes: usize,
        out: &mut [u8],
    ) -> impl Future<Output = Result<(), ModelError>> + Send {
        let (id, want) = (b.id, out.len());
        async move {
            let bytes = self
                .exec(Command::Dtoh {
                    id,
                    off_bytes,
                    want_bytes: want,
                })
                .await?
                .into_bytes("dtoh_at")?;
            if bytes.len() != want {
                return Err(ModelError::Msg(format!(
                    "dtoh_at: 回执 {}B != 请求 {want}B(off={off_bytes})",
                    bytes.len()
                )));
            }
            out.copy_from_slice(&bytes);
            Ok(())
        }
    }
    /// **批量分块读**(状态存储"整块搬出",2026-10-16):一次命令搬 N 段
    /// (`(块, 偏移字节, 长度字节)`),回执 = 各段按**入参顺序**拼接的字节。
    ///
    /// 为什么必须批:一个逻辑块 = 层数 × 2 个片段(0.8B 12 段 / 27B 32 段),
    /// 不批则每次搬出 12/32 次 actor 往返,收益被往返吃光(设计卷 §10.3 推论 B)。
    /// 默认实现 = 逐段 [`DeviceClient::dtoh_at`] 拼接(语义等价;GPU 面覆写为
    /// 单命令 `DtohBatch`)。
    fn dtoh_batch(
        &mut self,
        pieces: &[(&Bytes, usize, usize)],
    ) -> impl Future<Output = Result<Vec<u8>, ModelError>> + Send
    where
        Self: Sized,
    {
        #[allow(clippy::unnecessary_to_owned)]
        let owned: Vec<(Bytes, usize, usize)> = pieces
            .iter()
            .map(|(b, o, l)| ((*b).clone(), *o, *l))
            .collect();
        async move {
            let mut out = Vec::new();
            for (b, off, len) in &owned {
                let at = out.len();
                out.resize(at + *len, 0);
                self.dtoh_at(b, *off, &mut out[at..]).await?;
            }
            Ok(out)
        }
    }

    /// **批量分块写**(host → device,带偏移;状态存储"整块搬回")。
    /// 默认 = 逐段 pinned 租约上传(语义等价;GPU 面覆写为单命令 `HtodChunks`)。
    fn htod_batch(
        &mut self,
        writes: &[(&Bytes, usize, &[u8])],
    ) -> impl Future<Output = Result<(), ModelError>> + Send
    where
        Self: Sized,
    {
        #[allow(clippy::unnecessary_to_owned)]
        let owned: Vec<(Bytes, usize, Vec<u8>)> = writes
            .iter()
            .map(|(b, off, data)| ((*b).clone(), *off, data.to_vec()))
            .collect();
        async move {
            for (b, off, data) in &owned {
                let mut lease = self.alloc_pinned(data.len(), "iface:htod_batch").await?;
                lease.slice_bytes_mut()[..data.len()].copy_from_slice(data);
                self.upload_pinned_on(UpStream::Compute, lease, b, *off, data.len())
                    .await?;
            }
            Ok(())
        }
    }

    /// **零拷贝 H2D（借用直发；同步语义）**（2026-12-13）。
    ///
    /// 与 [`Self::htod_batch`] 的区别：**调用方不交出所有权** —— GPU 面直接拿
    /// `src` 的 host 地址发 `memcpyHtoDAsync`，CPU 零拷贝；回执前服务端
    /// `cuStreamSynchronize` ⇒ 返回时 `src` 已可安全释放（借用契约由本方法的
    /// "await 到完成"保证）。
    ///
    /// 为什么需要（实测）：16 GiB 的专家 bank 走 `htod_batch` 时，客户端
    /// `to_vec` 一次 + 服务端 pinned staging 再拷一次 ⇒ **32 GiB 的 CPU memcpy**
    /// （GGUF 装载 34 s 的地板就是这个，不是磁盘也不是 PCIe）。
    ///
    /// 缺省实现 = pinned 租约 + 拷贝（语义等价；只有 GPU 面能真零拷贝）。
    fn htod_borrowed(
        &mut self,
        block: &Bytes,
        offset_bytes: usize,
        src: &[u8],
    ) -> impl Future<Output = Result<(), ModelError>> + Send
    where
        Self: Sized,
    {
        let dst = block.clone();
        let off = offset_bytes;
        let len = src.len();
        let owned = src.to_vec();
        async move {
            let mut lease = self.alloc_pinned(len, "iface:htod_borrowed").await?;
            lease.slice_bytes_mut()[..len].copy_from_slice(&owned);
            self.upload_pinned_on(UpStream::Compute, lease, &dst, off, len)
                .await
        }
    }

    /// **注册（pin）一段已存在的 host 内存**（file-backed mmap / 匿名内存）。
    ///
    /// **零拷贝**：不搬数据、不改内容，只让驱动把它当 pinned 用 —— 之后
    /// `htod_borrowed*` 走真 DMA（同机实测 1.3 → 6.5 GB/s）。
    /// 必须与 [`Self::host_unregister`] 成对（pin 住的页不可回收）。
    /// 默认 = no-op（后端不支持 ⇒ 只是慢，不是错）。
    fn host_register(
        &mut self,
        _ptr: usize,
        _bytes: usize,
    ) -> impl Future<Output = Result<(), ModelError>> + Send
    where
        Self: Sized,
    {
        async { Ok(()) }
    }

    /// 解除 [`Self::host_register`]（调用前必须保证该区间的 DMA 已排空）。
    fn host_unregister(
        &mut self,
        _ptr: usize,
    ) -> impl Future<Output = Result<(), ModelError>> + Send
    where
        Self: Sized,
    {
        async { Ok(()) }
    }

    /// **零拷贝 H2D（不排空）**：只入队；回执 ≠ 已读完 ⇒ 调用方必须在此后
    /// 某次 [`Self::sync`] 之前保持 `src` 有效。装载期把几十发大拷贝排成一条
    /// 流水用（每发省掉一次流同步的固定成本）。默认 = 同步版（安全优先）。
    fn htod_borrowed_async(
        &mut self,
        block: &Bytes,
        offset_bytes: usize,
        src: &[u8],
    ) -> impl Future<Output = Result<(), ModelError>> + Send
    where
        Self: Sized,
    {
        self.htod_borrowed(block, offset_bytes, src)
    }

    /// **批量零拷贝 H2D（借用直发，不排空）**（2026-12-19）。
    ///
    /// 语义 = [`Self::htod_batch`] 的**一次往返** + [`Self::htod_borrowed_async`]
    /// 的**零拷贝**：服务端逐条把 `src` 的 host 地址交给 `memcpyHtoDAsync`，
    /// **不发数据、不发 pinned 租约**。调用方保证下一次 `sync` 之前所有 `src`
    /// 区间有效（装载期源 = mmap 只读页，整个进程生命周期有效）。
    ///
    /// 为什么需要（2026-12-19 实测）：Qwen4 K=E 全驻留专家 bank 的 seed 5.9 s
    /// 拆相后是 `staging 0.10 s + htod 5.87 s` —— 全在 DMA 面，因为
    /// `htod_batch` 会「客户端 `to_vec` + 服务端 pinned staging 再拷一次」
    /// （19 GiB 源 ⇒ 38 GiB CPU memcpy）。同机裸测：mmap 页 → 512 KiB 切片
    /// 直发 **8.3 GB/s**，pinned 源 12.8 GB/s，而走 `htod_batch` 只有 3.2 GB/s。
    ///
    /// 缺省实现 = 逐条 [`Self::htod_borrowed_async`]（语义等价；任何 face 可跑）。
    fn htod_borrowed_batch(
        &mut self,
        writes: &[(&Bytes, usize, &[u8])],
    ) -> impl Future<Output = Result<(), ModelError>> + Send
    where
        Self: Sized,
    {
        // 借用不能跨 await 持有（返回的 future 不携带入参生命周期）⇒ 只搬指针；
        // **有效期契约与 `htod_borrowed_async` 逐字相同**（调用方负责保活）。
        let raw: Vec<(Bytes, usize, usize, usize)> = writes
            .iter()
            .map(|(b, off, data)| ((*b).clone(), *off, data.as_ptr() as usize, data.len()))
            .collect();
        async move {
            for (b, off, ptr, len) in raw {
                // SAFETY：调用方承诺 ptr 在 sync 前有效（trait 方法契约）。
                let src = unsafe { std::slice::from_raw_parts(ptr as *const u8, len) };
                self.htod_borrowed_async(&b, off, src).await?;
            }
            Ok(())
        }
    }

    /// **批量零拷贝 H2D（可选落点流）**：`Compute` = 与图同流 FIFO；`H2d` =
    /// 异步搬运流，调用方在切换槽表/消费前必须 [`Self::fence_streams`]`(UpStream::H2d)`。
    ///
    /// 缺省实现按 [`Self::htod_borrowed_batch`] 的同步流语义执行（跨流后补 fence），
    /// 只有具备独立 H2d 流的后端覆写为真异步入队。
    fn htod_borrowed_batch_on(
        &mut self,
        stream: UpStream,
        writes: &[(&Bytes, usize, &[u8])],
    ) -> impl Future<Output = Result<(), ModelError>> + Send
    where
        Self: Sized,
    {
        let raw: Vec<(Bytes, usize, usize, usize)> = writes
            .iter()
            .map(|(b, off, data)| ((*b).clone(), *off, data.as_ptr() as usize, data.len()))
            .collect();
        let h2d = stream == UpStream::H2d;
        async move {
            for (b, off, ptr, len) in raw {
                // SAFETY：借用契约同 `htod_borrowed_batch`（调用方保活到 sync/fence）。
                let src = unsafe { std::slice::from_raw_parts(ptr as *const u8, len) };
                self.htod_borrowed_async(&b, off, src).await?;
            }
            if h2d {
                self.fence_streams(UpStream::H2d).await?;
            }
            Ok(())
        }
    }

    /// **swap = 一条原子命令**(设计卷 §15;2026-10-16):N 片一次提交、一次 ack。
    ///
    /// 语义:
    /// - **一次 ack = 全部片段完成**(同流保序)⇒ store 侧"落账"只需一次 await;
    /// - `conn` 随命令**进出**(移入、回执时原箱奉还)⇒ 单主、零锁;
    /// - 中途失败 = **整条失败**(不得留半态;调用方负责回滚账 / 响亮上抛);
    /// - 捕获窗内 = 结构化拒(时序归 engine,§10.3)。
    ///
    /// 层级无关:RAM 与 disk 只差 [`Connector`] 实现,server 侧代码零分支。
    /// 默认实现 = 逐片 `dtoh_at` / `alloc_pinned + upload_pinned` 循环
    /// (**语义等价**,任何 face 都能跑);GPU 面覆写为单命令 `Swap`。
    ///
    /// 回执奉还的 connector 用 [`Connector::unbox`] 取回具体类型。
    fn swap(
        &mut self,
        dir: SwapDir,
        pieces: &[SwapPiece],
        conn: Box<dyn Connector + Send>,
    ) -> impl Future<Output = Result<Box<dyn Connector + Send>, ModelError>> + Send
    where
        Self: Sized,
    {
        let owned: Vec<SwapPiece> = pieces.to_vec();
        async move {
            let mut conn = conn;
            // 句柄只取 id(与 `dtoh_at` 同口径 —— 字节级搬运不参与 dtype 校验)
            let handle = |p: &SwapPiece| Bytes::new(p.block, 0, Dtype::U8, 0);
            match dir {
                SwapDir::Out => {
                    for p in &owned {
                        let mut buf = vec![0u8; p.len];
                        self.dtoh_at(&handle(p), p.dev_off, &mut buf).await?;
                        conn.put(p.slot, p.conn_off, &buf)?;
                    }
                }
                SwapDir::In => {
                    for p in &owned {
                        let mut buf = vec![0u8; p.len];
                        conn.get(p.slot, p.conn_off, &mut buf)?;
                        let mut lease = self.alloc_pinned(p.len, "iface:swap_in").await?;
                        lease.slice_bytes_mut()[..p.len].copy_from_slice(&buf);
                        self.upload_pinned_on(
                            UpStream::Compute,
                            lease,
                            &handle(p),
                            p.dev_off,
                            p.len,
                        )
                        .await?;
                    }
                }
            }
            Ok(conn)
        }
    }

    /// **分离式 swap**(2026-10-27):提交命令后**不当场等**,返回可稍后 await 的回执。
    ///
    /// 为什么需要:把 KV 块沉到宿主的一次搬运在 27B/64k 档实测 **1.1 s**
    /// (1.8 GiB 的 D2H + 宿主拷贝 + 首次 pinned 分配),而这段时间 GPU 空转 ——
    /// 它与被沉的块**没有数据依赖**(视图不读它们),可以藏进"下一个 chunk
    /// 已入队、GPU 正在算"的窗口。调用方:提交 → 记在飞 → 安全点再 await。
    ///
    /// 纪律:
    /// - **默认 = 不支持**(响亮拒)—— 调用方必须回退到同步 [`Self::swap`];
    ///   不许给"假异步"的默认体(那会把失败藏起来);
    /// - 在飞期间 **conn 不回还** ⇒ 调用方不得重入第二条 swap(单主零锁);
    /// - 槽的安全由**派单方**守(plan 已把块标成在飞,commit 前不许复用)。
    fn swap_begin(
        &mut self,
        dir: SwapDir,
        pieces: &[SwapPiece],
        conn: Box<dyn Connector + Send>,
    ) -> Result<SwapWaiter, ModelError> {
        let _ = (dir, pieces, conn);
        Err(ModelError::Msg(
            "swap_begin: 本后端不提供分离式 swap(调用方应回退到 swap)".into(),
        ))
    }

    /// **能力自述**:本后端是否真能分离式 swap。
    ///
    /// 为什么要单独一条而不是"try 一下":
    /// - 拿 `swap_begin` 的 Err 当"不支持"会与**真失败**(队列关/参数错)
    ///   混为一谈 ⇒ 要么重复提交命令,要么把错误吞掉;
    /// - 引擎在**决策前**就要知道走哪条路径(同步/异步的表写法不同)。
    fn supports_swap_begin(&self) -> bool {
        false
    }

    /// 算子发射(COMPUTE 流,火后不理):Ok = 提交成功;同流保序,
    /// 与数据搬运的跨流先后靠回执时序/sync 建立(顺序语义,见 trait 级文档)
    fn launch(&mut self, msg: LaunchMsg) -> impl Future<Output = Result<Bytes, ModelError>> + Send {
        async move { self.exec(Command::Launch { msg }).await?.into_buf("launch") }
    }

    /// 全设备栅栏:三条流此前全部工作落定方回执(计时/步边界/捕获前净空)
    fn sync(&mut self) -> impl Future<Output = Result<(), ModelError>> + Send {
        async { self.exec(Command::Sync).await?.into_done("sync") }
    }

    /// **跨流依赖栅栏**（2026-12-18 立，见 [`UpStream`] 的跨流依赖律）：
    /// 让 `from` 流上**已入队**的全部工作，在其它流后续命令之前可见。
    ///
    /// 语义 = 在 `from` 记事件、其余流 `waitEvent` —— **设备端排队、零 host
    /// 阻塞**（对比 [`Self::sync`] 会阻塞到全设备排干）。默认实现退化为
    /// `sync()`（CPU/测试面语义等价）。
    ///
    /// 用途 = 大批量装载：`upload_pinned_on(H2d, …)` 之后、
    /// 消费这批块的 COMPUTE 发射之前。**不写也不算违约**（server 对
    /// "读 H2d 写入块"的命令会自动插等待），但显式写能让"装载面"
    /// 与"稳态面"在时间轴上分开，且捕获期可用。
    fn fence_streams(
        &mut self,
        _from: UpStream,
    ) -> impl Future<Output = Result<(), ModelError>> + Send {
        self.sync()
    }

    /// ★ **发射路由切换**(图外多流;2026-12-06 刀 B)。
    ///
    /// `sid`:0=H2D · 1=COMPUTE · 2=D2H · 3=COMPUTE_AUX。语义三条:
    /// - 切到**非 COMPUTE**:COMPUTE 记事件、目标流等它 ⇒ 支链从此刻起并行;
    /// - 切**回 COMPUTE**:**纯切换**(不建等待边 —— 要合口发 [`Self::launch_join`]);
    /// - 捕获期:由 server 转成图内 fork 边(`CaptureRoute` 同一实现)。
    ///
    /// 缺省 = 命令面(`Route`);无多流概念的后端(CPU)在 `exec` 面响亮拒。
    fn launch_route(&mut self, sid: u8) -> impl Future<Output = Result<(), ModelError>> + Send {
        async move { self.exec(Command::Route { sid }).await?.into_done("route") }
    }

    /// ★ **路由合口**(COMPUTE 等当前支流;图外版):支流记事件、COMPUTE 等它,
    /// 路由复位到 COMPUTE。
    fn launch_join(&mut self) -> impl Future<Output = Result<(), ModelError>> + Send {
        async { self.exec(Command::Join).await?.into_done("join") }
    }

    /// 中间块回收(E2a,2026-09-27):调用方声明这批块此后不再引用。
    /// 安全前提:回收前已收割所需数据(dtoh 回执即 COMPUTE 已排空);
    /// 图捕获期禁止(捕获块 = slab 切片,生命周期随图)。未知 id 容错
    /// 跳过(幂等)。默认 = `Command::Free`(无块账房的后端由自己的
    /// `exec` 决定语义;命令面统一收口)。
    fn free(&mut self, ids: &[u64]) -> impl Future<Output = Result<(), ModelError>> + Send {
        let ids = ids.to_vec();
        async move { self.exec(Command::Free { ids }).await?.into_done("free") }
    }

    /// **记账式归还（回执挂 `pending_writes`）**：与 [`Self::copy_batch_queued`]
    /// 同一条纪律——命令按序进服务端信道（同流 FIFO 保证消费方已排在前面），
    /// 客户端不在发射路径上等 ack；错误由下一个 chunk 边界的
    /// [`Self::settle_pending_writes`] 统一上抛。
    ///
    /// 存在理由：GPU 服务端是单派发线程，`flush` 的 Batch 发射会被设备队列
    /// 背压节流；其后的任何单条 `Free.exec().await` 都要排在整批 launch 之后
    /// （GPU 回执落点 = 该流排到此处的全部前序工作），把 chunk 间 host 构建
    /// 钉成串行空窗。缺省 = 直接 await（非 GPU 后端零改动）。
    fn free_queued(
        &mut self,
        ids: &[u64],
    ) -> impl Future<Output = Result<(), ModelError>> + Send
    where
        Self: Sized,
    {
        let ids = ids.to_vec();
        async move { self.free(&ids).await }
    }

    // ---- 跨卡对等映射(PP/TP 段间 hand-off;2026-12-16 用户裁决上收 trait)----
    //
    // **为什么上 trait**（用户 2026-12-16 裁决）：外部模块（engine 的 PP/TP 装配面）
    // 只许依赖 `DeviceClient`，不许 `client_mut()` 直通具体实现类 —— 否则
    // "接口不唯一/模块间两套规范"就成立了（TP 档当年的 D1 直通口是历史债）。
    //
    // **缺省 = 响亮拒**（P3：不静默降级）—— 不认识 peer 的后端（CPU/测试后端）
    // 一调用就得到明确错误，而不是"分配成功但指向垃圾"。
    //
    // **语义（v1）**：分配侧持有所有权（只它 `peer_release`），导入侧得到
    // **只读**别名（跨卡写在本机驱动上不可用，见施工单 §M4-D2D 实测）。
    /// 分配一块**对端可导入**的 VMM 块：`(本地块句柄, 供对端导入的凭据)`。
    fn peer_alloc(
        &mut self,
        bytes: usize,
        name: &str,
    ) -> impl Future<Output = Result<(Bytes, Vec<u8>), ModelError>> + Send {
        let name = name.to_string();
        async move {
            Err(ModelError::Msg(format!(
                "peer_alloc: 本后端不支持跨卡对等映射（bytes={bytes} name={name}）"
            )))
        }
    }

    /// 把对端的凭据导入为本卡 **只读** VA 别名（返回别名块句柄）。
    fn peer_import(
        &mut self,
        credential: Vec<u8>,
        bytes: usize,
        peer_uuid: &str,
        name: &str,
    ) -> impl Future<Output = Result<Bytes, ModelError>> + Send {
        let (credential, peer_uuid, name) = (credential, peer_uuid.to_string(), name.to_string());
        async move {
            let _ = (credential, peer_uuid, name);
            Err(ModelError::Msg(format!(
                "peer_import: 本后端不支持跨卡对等映射（bytes={bytes}）"
            )))
        }
    }

    /// 归还对等块：**本端分配的**（真还给驱动）与**导入的别名**（只摘本地映射）都可传；
    /// 所有权只在本端分配的一侧（导入侧绝不释放对端的分配）。
    fn peer_release(
        &mut self,
        ids: Vec<u64>,
    ) -> impl Future<Output = Result<(), ModelError>> + Send {
        async move {
            Err(ModelError::Msg(format!(
                "peer_release: 本后端不支持跨卡对等映射（ids={ids:?}）"
            )))
        }
    }

    /// **结清口径的归还**(N4 兜底;2026-10-20):调用方已把**借出登记结清**
    /// (store `drain_owner`:删登记 + 出三层账 + 摘池索引),这里只把块**真还驱动**
    /// —— 不再查池、不再补 `FreeEvent`(否则账本会记"幽灵归还")。
    ///
    /// 缺省 = 与 [`DeviceClient::free`] 同(无账本的后端没有"结清"这回事)。
    fn free_settled(&mut self, ids: &[u64]) -> impl Future<Output = Result<(), ModelError>> + Send {
        self.free(ids)
    }

    /// f32 直传(流式装载,2026-09-26):owned Vec<f32> **所有权移入**
    /// —— 消费端(装载域)的数据免 f32→LE→f32 字节往返,move 进消息
    /// 后随 server 消费消亡。默认 = LE 编码走 [`DeviceClient::htod`]
    /// (字节世界后端零改动);eval 域的 Htod 声明仍走旧 htod。
    fn htod_f32(
        &mut self,
        shape: &Shape,
        data: Vec<f32>,
        name: &str,
    ) -> impl Future<Output = Result<Bytes, ModelError>> + Send
    where
        Self: Sized,
    {
        async move {
            let bytes: Vec<u8> = data.iter().flat_map(|f| f.to_le_bytes()).collect();
            self.htod_on(UpStream::Compute, Dtype::F32, shape, &bytes, name)
                .await
        }
    }

    /// pinned 主机缓冲租约(流式装载的 DMA 源;转换直写 → move 上传)。
    /// `_name` = 租约点名(全量记名纪律;本缺省实现是 host 占位面,不建账
    /// ⇒ 有意不存;GPU 面由 `GpuClient` 把名字带进 `Command::AllocPinned`)
    fn alloc_pinned(
        &mut self,
        bytes: usize,
        _name: &str,
    ) -> impl Future<Output = Result<Box<dyn PinnedRegion + Send>, ModelError>> + Send
    where
        Self: Sized,
    {
        async move { Ok(Box::new(HeapRegion(vec![0u8; bytes])) as _) }
    }

    /// **pinned host-mapped 段分配**(UVA 别名;PLE 大表 / TP host staging)。
    ///
    /// 返回 `(块句柄, host 地址)`；host 地址给同进程对端 [`Self::host_attach`]。
    /// 不依赖 P2P/BAR1；只在建图前调用。默认 = 本后端无 host-mapped 段
    /// （CPU/mock），**结构化拒**而不是退化成普通内存（语义不同）。
    fn host_alloc(
        &mut self,
        _bytes: usize,
        _name: String,
    ) -> impl Future<Output = Result<(Bytes, u64), ModelError>> + Send
    where
        Self: Sized,
    {
        async move {
            Err(ModelError::Msg(
                "本设备没有 host-mapped 段能力（host_alloc）；PLE 大表/TP host 通道不可用".into(),
            ))
        }
    }

    /// **attach 到已有 host-mapped 段**（不拥有、不 free；同进程/UVA）。
    /// 默认 = 不支持（见 [`Self::host_alloc`]）。
    fn host_attach(
        &mut self,
        _host: u64,
        _bytes: usize,
        _name: String,
    ) -> impl Future<Output = Result<Bytes, ModelError>> + Send
    where
        Self: Sized,
    {
        async move {
            Err(ModelError::Msg(
                "本设备没有 host-mapped 段能力（host_attach）".into(),
            ))
        }
    }

    /// **host-mapped 释放**（owner 真释放；attach 侧只销账）。
    fn host_release(
        &mut self,
        _ids: Vec<u64>,
    ) -> impl Future<Output = Result<(), ModelError>> + Send
    where
        Self: Sized,
    {
        async move {
            Err(ModelError::Msg(
                "本设备没有 host-mapped 段能力（host_release）".into(),
            ))
        }
    }

    /// **staging 池预热**(2026-10-27;设备侧语义见 `Command::PinnedPrewarm`)。
    ///
    /// 默认 = 无操作(无 pinned 码头的后端不需要):"没有这回事"与"预热了 0 个桶"
    /// 在返回的计数上区分得开。
    fn prewarm_pinned(
        &mut self,
        _bytes: usize,
    ) -> impl Future<Output = Result<(usize, usize), ModelError>> + Send
    where
        Self: Sized,
    {
        async move { Ok((0, 0)) }
    }

    /// pinned 租约上载（**异步语义 = [`Self::upload_pinned_async`]** 的历史别名；
    /// 新代码请用带后缀的名字，一眼能看出要不要建序）。
    ///
    /// 语义：**提交即回执 —— 只保证已入队**,
    /// 不保证落地。消费方见 [`UpStream`] 的**跨流依赖律**:
    /// 落 `Compute` = 与消费同流(推荐);落 `H2d` = 必须
    /// [`Self::fence_streams`]`(H2d)` 或依赖 server 自动序(捕获期会拒)。
    /// 租约所有权移入 server,完成回调归还池。在途块数调用方自限(防码头膨胀)。
    /// pinned 租约上载，**主流（COMPUTE）**——**新档**；旧的 `upload_pinned` 语义
    /// 整体平移到了 [`Self::upload_pinned_async`]（H2d 异步），老调用点行为不变。
    ///
    /// 落 COMPUTE = 与消费它的发射**同流 FIFO** ⇒ 「搬完才算」由硬件给出，
    /// 跨流竞态在结构上不可能（零事件零栅栏）。装载/换页/任何"搬完马上算"
    /// 的场合**一律用本口**。名字带 `_sync` 与 [`Self::htod_sync`] 对称
    /// （两者同属"H2D 家族"：同一份内容、两种落点）。
    ///
    /// ⚠️ **不保留裸名 `upload_pinned`**：同名不同义 = 两套规范（用户裁决：
    /// 旧名的语义已经是异步，不能把旧名挪给新语义）。
    fn upload_pinned_sync(
        &mut self,
        buf: Box<dyn PinnedRegion + Send>,
        dst: &Bytes,
        offset_bytes: usize,
        len_bytes: usize,
    ) -> impl Future<Output = Result<(), ModelError>> + Send
    where
        Self: Sized,
    {
        self.upload_pinned_on(UpStream::Compute, buf, dst, offset_bytes, len_bytes)
    }

    /// pinned 租约上载，**异步（H2d 批量面）**：**提交即回执 —— 只保证已入队**。
    /// 消费前必须 [`Self::fence_streams`]`(UpStream::H2d)`（或依赖 server 自动序）。
    ///
    /// 只有真要"搬运与计算**并行**"时才用（换页预取 / 大权重流式装载与上一段
    /// 计算重叠）；其余一律用不带后缀的 [`Self::upload_pinned`]。
    fn upload_pinned_async(
        &mut self,
        buf: Box<dyn PinnedRegion + Send>,
        dst: &Bytes,
        offset_bytes: usize,
        len_bytes: usize,
    ) -> impl Future<Output = Result<(), ModelError>> + Send
    where
        Self: Sized,
    {
        self.upload_pinned_on(UpStream::H2d, buf, dst, offset_bytes, len_bytes)
    }

    /// 上传租约:buf 所有权移入,DMA/拷贝到 dst+offset_elems;
    /// buf 由后端回收(页锁池/释放)。默认 = 不支持。
    /// [`Self::upload_pinned`] 的**流可选**版(2026-10-17;参数面走 Compute)
    fn upload_pinned_on(
        &mut self,
        _stream: UpStream,
        buf: Box<dyn PinnedRegion + Send>,
        dst: &Bytes,
        offset_bytes: usize,
        len_bytes: usize,
    ) -> impl Future<Output = Result<(), ModelError>> + Send
    where
        Self: Sized,
    {
        self.upload_pinned_async(buf, dst, offset_bytes, len_bytes)
    }

    /// 块内分块写入(流式装载,2026-09-26):向已 alloc 的块在
    /// offset_elems 处写入 data —— 大张量 128MB 分块流式上传的执行面,
    /// 装载域主机在途只余单块。默认 = 不支持。
    /// **块内字节写入（指定流）**（2026-12-16）：语义与 [`Self::write_block_f32_on`]
    /// 同（上传落哪条流 = 顺序义务归谁），但**不做 f32↔bytes 往返** ——
    /// 表本体本来就是 u32 字，多转两次等于每 chunk 白烧两次全表拷贝。
    /// **收掉所有"在飞的写 ack"**（2026-12-16；见 `GpuClient::pending_writes`）。
    ///
    /// 写法（`write_chunk_on` / `htod` 小表）只发起不等待；由调用方在**下一个
    /// chunk 边界 / turn 边界**调本方法统一收，错误在收时响亮上抛。
    /// 缺省 = 无在飞写（其他后端）。
    fn settle_pending_writes(&mut self) -> impl Future<Output = Result<(), ModelError>> + Send {
        async { Ok(()) }
    }

    /// **块内字节写入（延迟 ack）**（2026-12-16）：把"发起"与"等 ack"拆开。
    ///
    /// 为什么需要：`HtodChunk` 的 ack 落点 = 该流排到该命令处的**全部前序工作**
    /// （`notify` 的流回调语义），而 PP 的 GDN 序列表走 COMPUTE ⇒ 每 chunk 白等
    /// 前几个 chunk 的核（实测 `pp.gdn_tables` 20 ms/chunk）。A/B 双缓冲已经保证
    /// 这块槽要到 **2 个 chunk 之后**才被读 ⇒ 这个 ack 可以推到下一拍再收。
    ///
    /// 缺省 = 直接 await（等价于 [`Self::write_bytes_on`]，非 GPU 后端零改动）。
    fn write_bytes_on_deferred(
        &mut self,
        stream: UpStream,
        dst: &Bytes,
        offset_bytes: usize,
        data: Vec<u8>,
    ) -> std::pin::Pin<Box<dyn Future<Output = Result<(), ModelError>> + Send>>
    where
        Self: Sized,
    {
        let _ = (stream, dst, offset_bytes, data);
        Box::pin(async {
            Err(ModelError::Msg(
                "write_bytes_on_deferred: 此后端未实现（延迟 ack 写）".into(),
            ))
        })
    }

    /// **记账式块内字节写（回执交给 `settle_pending_writes`）**（2026-12-16）。
    ///
    /// 与 [`Self::write_bytes_on_deferred`] 的差别：那个把"回执"作为返回值交给
    /// 调用方保管（调用方自己决定何时 `await`）；本口**把回执挂到后端的在飞清单**
    /// （`GpuClient::pending_writes`），由下一个 chunk 边界 / turn 边界的
    /// [`Self::settle_pending_writes`] 统一收并**响亮上抛**错误。
    ///
    /// 存在理由（PP 段间流水，2026-12-16）：早扣的驱动面里 `HtodChunk` 的 ack
    /// 落点 = **该流排到该命令处的全部前序工作**（`notify` 流回调），而 prefill
    /// 每个 chunk 有二十多个小表 Htod（QSA 步表 11 张 × 2 段 + 输入束）⇒ 每拍
    /// 被扣停二十多次（实测 `ev.htod` 66 ms/chunk），主机与设备**完全不重叠**。
    /// 这些表的内容只被**同一条流**上紧随其后的核读 ⇒ 同流 FIFO 已结构性保序，
    /// 回执只用于"捞错误 + 归还 pinned 码头"，可以推到下一拍再收。
    ///
    /// 缺省 = 直接 await（等价于 [`Self::write_bytes_on_deferred`]，非 GPU 后端零改动）。
    fn write_bytes_on_queued(
        &mut self,
        stream: UpStream,
        dst: &Bytes,
        offset_bytes: usize,
        data: Vec<u8>,
    ) -> impl Future<Output = Result<(), ModelError>> + Send
    where
        Self: Sized,
    {
        async move {
            self.write_bytes_on_deferred(stream, dst, offset_bytes, data)
                .await
        }
    }

    fn write_bytes_on(
        &mut self,
        _stream: UpStream,
        _dst: &Bytes,
        _offset_bytes: usize,
        _data: Vec<u8>,
    ) -> impl Future<Output = Result<(), ModelError>> + Send {
        async {
            Err(ModelError::Msg(
                "write_bytes_on: 此后端未实现（需块内字节写 + 流选择）".into(),
            ))
        }
    }

    fn write_block_f32(
        &mut self,
        _dst: &Bytes,
        _offset_elems: usize,
        _data: &[f32],
    ) -> impl Future<Output = Result<(), ModelError>> + Send {
        async { Err(ModelError::Msg("write_block_f32: 此后端未实现".into())) }
    }

    /// **带流选择的块内写入**(2026-10-17;用户裁决"参数面必须与消费方同流"):
    ///
    /// 上传落在哪条流 = **顺序义务的归属**。默认口走 H2D 流(批量面:装载/
    /// 换页,跨流 ⇒ 消费方需事件序);**参数面**(图输入槽/小表 —— 只有几 KB、
    /// 且紧接着就被同一次发射消费)应走 [`UpStream::Compute`]:与 kernel/图发射
    /// **同流 FIFO** ⇒ 结构上不可能缺序,同时省掉"等回执"的主机往返。
    ///
    /// 默认实现退化到老口(其他后端/mock 零改动)。
    fn write_block_f32_on(
        &mut self,
        _stream: UpStream,
        dst: &Bytes,
        offset_elems: usize,
        data: &[f32],
    ) -> impl Future<Output = Result<(), ModelError>> + Send
    where
        Self: Sized,
    {
        self.write_block_f32(dst, offset_elems, data)
    }

    /// [`Self::write_block_f32_on`] 的批量版(同律)
    fn write_blocks_f32_on(
        &mut self,
        _stream: UpStream,
        writes: &[(&Bytes, usize, &[f32])],
    ) -> impl Future<Output = Result<(), ModelError>> + Send
    where
        Self: Sized,
    {
        self.write_blocks_f32(writes)
    }

    /// 批量块内写入(S1,2026-09-30):decode 每步多槽装填合一次设备
    /// 往返(单 ack 保序协议不变 —— ack = 全部写完)。默认 = 逐块循环
    /// write_block_f32;GPU 后端覆写为批量命令(省 per-write 回执税)。
    fn write_blocks_f32(
        &mut self,
        writes: &[(&Bytes, usize, &[f32])],
    ) -> impl Future<Output = Result<(), ModelError>> + Send
    where
        Self: Sized,
    {
        async move {
            // 参数面(槽/小表)批量写 ⇒ Compute(同流;H2D 面留给显式批量口)
            for (dst, off, data) in writes {
                self.write_block_f32_on(UpStream::Compute, dst, *off, data)
                    .await?;
            }
            Ok(())
        }
    }

    /// **复合分配（arena）申请**（2026-12-17）：交一组段声明，服务端算偏移、
    /// 分配一块设备内存、发 arena id。返回 `(arena, manifest)`。
    ///
    /// **契约**：客户端此后只能用 `Arg::Segment{arena, seg}` 引用这些段，
    /// **不许**自己算偏移（偏移只在服务端账上）。默认 = 不支持（CPU face 等）。
    fn alloc_layout(
        &mut self,
        _segs: &[crate::contract_vocab::SegDecl],
        _total_hint: usize,
        _name: &str,
    ) -> impl Future<Output = Result<(u64, crate::contract_vocab::ArenaManifest), ModelError>> + Send
    {
        async {
            Err(ModelError::Msg(
                "alloc_layout: 此后端未实现（复合分配只在支持 arena 的后端上）".into(),
            ))
        }
    }

    /// **复合分配注销**（解绑 + 归还底层块）。默认 = 不支持。
    fn free_layout(&mut self, _arena: u64) -> impl Future<Output = Result<(), ModelError>> + Send {
        async { Err(ModelError::Msg("free_layout: 此后端未实现".into())) }
    }

    /// **写复合分配的一段**（2026-12-17）。
    ///
    /// 参数三条约束（服务端逐条校验，失败即响亮 Err）：
    /// 1. `dtype` 必须与 `alloc_layout` 时的声明一致（挡住“把 f32 字节写进
    ///    f16 段”这类错位）；
    /// 2. `off_bytes`/`data.len()` 必须按 `dtype` 元素宽对齐；
    /// 3. `off_bytes + data.len() ≤ 段长`（**段内**越界，不是块内 —— 块内越界
    ///    在协议上不可表达）。
    ///
    /// 缺省 = 亮响“未实现”（不静默丢弃：丢一次写 = 该表保持零值/旧值）。
    fn write_seg(
        &mut self,
        _arena: u64,
        _seg: u32,
        _off_bytes: usize,
        _dtype: Dtype,
        _data: Vec<u8>,
    ) -> impl Future<Output = Result<(), ModelError>> + Send {
        async {
            Err(ModelError::Msg(
                "write_seg: 此后端未实现（复合分配段写入）".into(),
            ))
        }
    }

    /// **批量写段**（一条命令 + 一个流回调；2026-12-17）。
    ///
    /// 为什么必须批：每次单写要挂一个流回调收尾，回调会打断驱动的提交批处理
    /// —— 实测 prefill 每 chunk 19 张表 ⇒ **+9 ms/chunk**（−7% 总吞吐）。
    /// 一个 chunk 的输入表 = 本命令的两三条（每 arena 一条）。
    ///
    /// 缺省 = 逐条 `write_seg`（非 GPU 后端零改动；错误语义逐条同）。
    fn write_segs(
        &mut self,
        writes: &[crate::contract_vocab::SegWrite],
    ) -> impl Future<Output = Result<(), ModelError>> + Send {
        async move {
            for w in writes {
                self.write_seg(w.arena, w.seg, w.off_bytes, w.dtype, w.bytes.clone())
                    .await?;
            }
            Ok(())
        }
    }

    /// **记账式批量写段**（回执交给 `settle_pending_writes`）。
    /// 缺省 = 直接 await（等价于 [`Self::write_segs`]）。
    fn write_segs_queued(
        &mut self,
        writes: &[crate::contract_vocab::SegWrite],
    ) -> impl Future<Output = Result<(), ModelError>> + Send
    where
        Self: Sized,
    {
        async move { self.write_segs(writes).await }
    }

    /// **记账式写段**（回执交给 `settle_pending_writes`，2026-12-17）。
    ///
    /// 语义同 [`Self::write_seg`]；差别只在“何时等回执”：本口把 ack 挂进
    /// 后端的在飞清单，由下一个 chunk 边界统一收并响亮上抛。
    /// 缺省 = 直接 await（等价于 `write_seg`，非 GPU 后端零改动）。
    fn write_seg_queued(
        &mut self,
        arena: u64,
        seg: u32,
        off_bytes: usize,
        dtype: Dtype,
        data: Vec<u8>,
    ) -> impl Future<Output = Result<(), ModelError>> + Send
    where
        Self: Sized,
    {
        async move { self.write_seg(arena, seg, off_bytes, dtype, data).await }
    }

    /// 块清零(设备侧 memset;2026-09-26 引擎 turn-open 定谳:GDN 状态
    /// 1.2GB 走 host 往返清零 = 14s,memset 后 ~ms 级)。默认 = 不支持。
    fn memset_zero(
        &mut self,
        _dst: &Bytes,
        _len_bytes: usize,
    ) -> impl Future<Output = Result<(), ModelError>> + Send {
        async { Err(ModelError::Msg("memset_zero: 此后端未实现".into())) }
    }

    /// **复合口(E3):上传并计算** —— 一次(可分块)搬运 + 一次发射,两者之间的
    /// 序由实现方保证(**设备端事件序**,零 host 阻塞)。需要跨流序的调用点
    /// 只用本口,不自己拼"上传 + 栅栏 + 发射"。
    ///
    /// 默认不支持(只有能跨流定序的 face 实现;天然同步的后端无需它)。
    fn upload_and_launch(
        &mut self,
        _dst: &Bytes,
        _chunks: Vec<UpChunk>,
        _msg: LaunchMsg,
    ) -> impl Future<Output = Result<Bytes, ModelError>> + Send {
        async { Err(ModelError::Msg("upload_and_launch: 此后端未实现".into())) }
    }

    /// **复合口(E3):计算并回读** —— 一次发射 + 一次回读;序同样由实现方保证
    /// (发射 → 等该流落定 → 回读),**禁退化成 host 全排空**。默认不支持。
    fn launch_and_harvest(
        &mut self,
        _msg: LaunchMsg,
        _id: u64,
        _want_bytes: usize,
    ) -> impl Future<Output = Result<Vec<u8>, ModelError>> + Send {
        async { Err(ModelError::Msg("launch_and_harvest: 此后端未实现".into())) }
    }

    /// **块账本投影**(调试面;默认不支持):全活块 (id, 字节, dtype, 地址, 账本)。
    fn block_ledger_dump(
        &mut self,
    ) -> impl Future<Output = Result<Vec<BlockLedgerRow>, ModelError>> + Send {
        async { Err(ModelError::Msg("block_ledger_dump: 此后端未实现".into())) }
    }

    /// **设备池回收**(内存面;默认不支持):把 `cudaMallocAsync` 池里
    /// **已 free 但仍被池缓存**的块还给 OS,回释放字节数。
    ///
    /// 为什么需要:池属性 `RELEASE_THRESHOLD=UINT64_MAX`(性能面:不还 OS)
    /// 意味着**装载期暂存/临时块 free 之后仍占卡**(nvidia-smi 计入 used)。
    /// 27B AWQ 单卡实测:装载收尾(暂存 free)后跑图期峰值贴顶,0.6MiB 分配
    /// `CUDA_ERROR_OUT_OF_MEMORY`(2026-10-16 组测确定性复现)⇒ 装载收尾
    /// 调一次本口,把 156MB 级"死账"还给 OS。
    fn mem_pool_trim(&mut self) -> impl Future<Output = Result<u64, ModelError>> + Send {
        async { Err(ModelError::Msg("mem_pool_trim: 此后端未实现".into())) }
    }

    /// **设备池账**(内存面;默认不支持):(used, used_high, reserved, reserved_high)。
    ///
    /// 为什么要它:`RELEASE_THRESHOLD=∞` 下**已 free 的块仍占物理显存**(池缓存);
    /// 引擎块账只见 live ⇒ 物理 − live = 池缓存,这部分**不在任何账上**。
    /// 双 rank 下它只长在 peer 一侧(2026-10-20 §23.9 实测 +3.3 GiB),
    /// 不给治理面一个读数就只能瞎猜。
    fn mem_pool_stats(
        &mut self,
    ) -> impl Future<Output = Result<(u64, u64, u64, u64), ModelError>> + Send {
        async { Err(ModelError::Msg("mem_pool_stats: 此后端未实现".into())) }
    }

    /// **跨流序记账**（诊断/门；只读）：`(h2d 记账块数, 自动补序次数)`。
    ///
    /// 用途 = 让 [`UpStream`] 跨流依赖律的**兜底面真的生效**成为可断言事实
    /// （门：`crates/backends/cuda/tests/stream_order_gate.rs`）——
    /// 否则这类"偶尔坏"的竞态只能靠运气复现。
    fn stream_order_stats(
        &mut self,
    ) -> impl Future<Output = Result<(u64, u64), ModelError>> + Send {
        async { Err(ModelError::Msg("stream_order_stats: 此后端未实现".into())) }
    }

    /// **设备显存实况**(只读):`(free, total)` 字节。
    ///
    /// 为什么必须走设备线程:查询(`cuMemGetInfo`)要求**当前上下文**在调用
    /// 线程上;只有 server 线程持有 CUDA ctx。boot 分相取证(`[vram-phase]`)
    /// 与 `/debug/vram` 的驱动残差都吃这口。默认 = 不支持(CPU/mock 后端)。
    fn mem_info(&mut self) -> impl Future<Output = Result<(u64, u64), ModelError>> + Send {
        async { Err(ModelError::Msg("mem_info: 此后端未实现".into())) }
    }

    /// 设备内块→块拷贝(E2c:GDN 快照拍摄/恢复 —— 会话格 ↔ 快照缓冲
    /// D2D,免 PCIe 往返;双方偏移字节口径,长度 = 拷贝字节数)。
    /// 默认 = 不支持。
    fn copy_block_at(
        &mut self,
        _src: &Bytes,
        _src_off_bytes: usize,
        _dst: &Bytes,
        _dst_off_bytes: usize,
        _len_bytes: usize,
    ) -> impl Future<Output = Result<(), ModelError>> + Send {
        async { Err(ModelError::Msg("copy_block_at: 此后端未实现".into())) }
    }

    /// **图窗块的回收语义**(2026-10-19 步 3):捕获窗内自产的块是否**由后端回收**
    /// (客户端不必 `free`)。
    ///
    /// - CUDA 档:`true` —— 捕获期 `alloc` 走 `carve_block`(slab 切片),`graph_destroy`
    ///   / `graph_abort` 把窗内自产块**整批移出块账房**;空窗 `graph_end` 失败也整批回收。
    /// - 纯 host mock:`false`(默认)—— 块交给调用方后续 `free`。
    ///
    /// **契约(设 `true` 的后端必须三条都满足)**:
    /// ① `graph_abort` 成功 ⇒ 本窗自产块整批回收;
    /// ② `graph_destroy(gid)` 成功 ⇒ 该图自产块整批回收;
    /// ③ `graph_end` **空窗失败**(窗内零发射)⇒ 整批回收(窗随之关闭)。
    ///
    /// 为什么要有这条自述:`DeviceHandle` 的**事件账**必须与块账房**逐块对齐** ——
    /// 而"窗失败/图退休时那些块去哪了"是后端知识(两档语义真的不同:GPU 整批回收 /
    /// host mock 交调用方)。猜 = 静默错账;自述 = 显式契约。
    fn window_blocks_auto_reclaimed(&self) -> bool {
        false
    }

    /// 面句柄克隆(E5-M4:verify 图第二个 GraphPlan 需要独立 face 句柄;
    /// 仅可安全克隆的句柄后端覆写 —— GpuClient = actor 发送端 Arc,CPU
    /// 面不可克隆)。默认 = None(引擎侧回落 eager verify 路)。
    fn face_clone(&self) -> Option<Self>
    where
        Self: Sized,
    {
        None
    }

    /// **设备 SM(多处理器)数** —— 计算单元真值。
    ///
    /// 用途:XQA 的 KV-split 启发式参数 `sm_count`(原为引擎里硬编码
    /// `XQA_SM_COUNT = 84` = sm86 双卡;3080 = 68 ⇒ 启发式系统性偏大)。
    /// 语义:同步小查询(后端可缓存);**默认 = 不支持** ⇒ 结构化拒(不猜数字),
    /// 调用方自行决定回退(引擎面回退到既有常量并**响亮告警**)。
    fn sm_count(&mut self) -> impl Future<Output = Result<usize, ModelError>> + Send
    where
        Self: Sized,
    {
        async { Err(ModelError::Msg("sm_count: 该后端未提供设备属性查询".into())) }
    }

    /// **设备代际** —— 运行期代际真值(`是 sm_86 还是 sm_120`)。
    ///
    /// 用途:引擎 boot 把设备自述的代际写进 `EnvProvider::hw`,选核/能力面
    /// (`dispatch` / `QuantGemm` / 日志)全部由此派生;
    /// 与**构建期**真值(Cargo feature `arch-smXX` 写进 cubin 的 `CUBIN_ARCHS`)由
    /// 装配期架构门在 boot 时对齐(不在编译集内 = 拒启)。
    ///
    /// 语义 = 同步小查询(纯属性读,不含 GPU 活;后端可缓存);
    /// **默认 = 不支持** ⇒ 结构化拒(不猜代际 —— 猜错就是选错 kernel 臂),
    /// 纯 host face 与无卡测试场自然落到这个默认。
    fn device_arch(&mut self) -> impl Future<Output = Result<crate::Arch, ModelError>> + Send
    where
        Self: Sized,
    {
        async {
            Err(ModelError::Msg(
                "device_arch: 该后端未提供设备代际查询".into(),
            ))
        }
    }

    /// 设备内批量块→块拷贝(E5-M4:spec 快照 capture/restore 的 192 次
    /// 逐块往返收敛为一次命令;单 ack = 全部已入流)。默认 = 逐条
    /// copy_block_at(CPU face / 未覆写后端语义等价)。
    fn copy_batch(
        &mut self,
        copies: &[(Bytes, usize, Bytes, usize, usize)],
    ) -> impl Future<Output = Result<(), ModelError>> + Send {
        // 结构性豁免(clippy::unnecessary_to_owned):此处不能改 `copies.iter().cloned()` ——
        // 返回的 future 在 2021 edition RPIT 下不捕获 `copies` 的生命周期,
        // 必须先 clone 成 owned 迭代器才能移入 async 块。allow 而非改写。
        #[allow(clippy::unnecessary_to_owned)]
        let mut it: std::vec::IntoIter<(Bytes, usize, Bytes, usize, usize)> =
            copies.to_vec().into_iter();
        async move {
            for (src, so, dst, doff, len) in it.by_ref() {
                self.copy_block_at(&src, so, &dst, doff, len).await?;
            }
            Ok(())
        }
    }

    /// **记账式批量拷贝**（2026-12-16）：与 [`Self::copy_batch`] 同语义（字节落点
    /// 一致、同流 FIFO 保序），区别只在**回执**：
    ///
    /// 默认实现 = 直接等（CPU face / 未覆写后端）；CUDA 档把它挂进
    /// `pending_writes`，由下一个 chunk 边界的 `settle_pending_writes` 统一收。
    ///
    /// 为什么需要它：服务端是**单派发线程**，一批 launch 的执行期间任何 `submit`
    /// 的 ack 都要排队 ⇒ PP 段间搬运（紧随首段整批 launch 之后）等一次 = 等
    /// 整段算完（实测 `pp.p2p.copy0` p50 **50.9 ms**，占 chunk 墙钟的一半）。
    fn copy_batch_queued(
        &mut self,
        copies: &[(Bytes, usize, Bytes, usize, usize)],
    ) -> impl Future<Output = Result<(), ModelError>> + Send {
        self.copy_batch(copies)
    }

    /// 带偏移的块清零(E2b:GDN 状态按格重置 —— 格 = 块内等分行,
    /// offset_bytes = 格号 × 行字节;多会话各清各格,互不踩)。默认 =
    /// 委托整块 memset_zero(offset = 0 时语义等价)
    fn memset_zero_at(
        &mut self,
        dst: &Bytes,
        offset_bytes: usize,
        len_bytes: usize,
    ) -> impl Future<Output = Result<(), ModelError>> + Send {
        async move {
            if offset_bytes == 0 {
                return self.memset_zero(dst, len_bytes).await;
            }
            Err(ModelError::Msg("memset_zero_at: 此后端未实现".into()))
        }
    }

    /// 装载并发句柄(可选能力,2026-09-26 M-e loader 性能):返回 k 个
    /// 可独立驱动的 client 句柄克隆 —— 多协程各持一个,host 侧布局变换
    /// 与设备拷贝在 server 线程上流水重叠。默认 None = 顺序装载(单 face)。
    fn loader_faces(&self, _k: usize) -> Option<Vec<Self>>
    where
        Self: Sized,
    {
        None
    }
}
