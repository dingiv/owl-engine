//! owl-iface —— 后端硬件抽象层(HAL)。
//!
//! ---
//! ## ⚠️ 历史设计记录(非规范)—— 2026-10-16 登记(D1 派生裁决)
//!
//! 本文件的 `Backend`/`Device`/`Pool` 三 trait 及其 peer 三件套
//! (`Pool::malloc_peer_shared` / `Device::enable_peer_access` /
//! `Device::map_remote`)是 **A6 声明面**。**全仓零实现零调用**
//! (无 `impl Device for` / `impl Pool for`;peer 三件套 0 引用)。
//!
//! **peer 面的当前规范** = `owl-cuda::command` 的
//! `PeerAlloc` / `PeerImport` / `PeerRelease` 三命令 + `GpuCtx` 账房
//! (裁决 D1:直扩 `Command`,不实现 iface 池 trait —— 出处
//! `docs/arch/TP2-施工设计.md` §7.0)。
//! **实现/调用 peer 面前先读施工设计,不要照本文件的声明。**
//!
//! 保留本文件的理由:① 它是 A6 的设计出处(历史考古);② 本文件的
//! `contract` 面(`Bytes`/`DeviceClient`/`numel`/…)仍是**现役**。
//! ---
//!
//! 分层契约(charter §四 + REQ-HW-01 的后端级推广):
//!
//! ```text
//! core / scheduler      ← 只认识 iface 的 trait 与词汇类型
//!        ↓ 静态分发(泛型,零虚表)
//! backends/cuda         ← impl Backend(CUDA 厂商栈)
//! backends/rocm ...     ← 未来厂商栈,注册即可,上层零改动
//!
//! Backend(厂商栈) 1 : N Device(卡)
//! Device = 账本 + 池组 + 相位机的唯一宿主(设备隔离律)
//! ```
//!
//! 三元关系(2026-09-22 裁决,修正版):
//! - **Backend = 厂商硬件操作 API 家族**(CUDA 栈/ROCm 栈):负责枚举
//!   设备、按 UUID 打开设备;不记账;
//! - **Device = 某厂商栈下的一个具体硬件实例**:一卡 = 一 Device =
//!   一个独立账本 + 一组池 + 一个相位机;一切分配原语在 Device 上;
//! - **Pool = Device 账本里的容量承诺**(A5.1 分解表一行),Buf ∈ Pool。
//!
//! 设计律:
//! - **选后端是配置期决策**(REQ-CODE-01):主路径静态分发,关联类型
//!   池块为字节面(`Bytes`);类型标注归上层张量。
//! - **词汇类型归 iface**:MemPhase/MemStats/BackendError 定义在此,
//!   后端实现只许实现语义,不许另造词汇(否则上层就要写 match 适配)。
//! - **buffer 契约最小面**:DevBuf 只暴露 len/device_ptr/域标记;
//!   后端特有的能力(如 cuda 的 stream 句柄)走下沉扩展 trait,
//!   不污染通用契约。

/// **契约词汇:代际标识**(`Arch`/`Caps`/`Family`)。
///
/// 2026-10-29 反置:定义从 `owl-kernels` 搬回接口层;`kernels::arch` 变成
/// re-export 兼容层。`kernels/build.rs` 仍以 `#[path]` 直接引同一份文件。
pub mod arch;
pub use arch::{Arch, Caps, Family};

pub mod command;
pub mod contract;
/// **契约词汇面**(Dtype/Bytes/Arg/LaunchMsg/KernelSource/OpError/OpId/Hw/OpEnv…)。
///
/// 2026-10-29 反置:定义从 `owl-kernels::contract`/`driver` 搬回接口层;
/// `contract` 模块整体 re-export(旧路径 `owl_iface::contract::X` 不变),
/// `owl_kernels::contract` / `owl_kernels::driver::{Hw,OpEnv}` 继续可用。
pub mod contract_vocab;
/// **DeviceHandle:分配账 + 命令面**(2026-10-19;设计卷 device-命令面与分配账)
pub mod handle;

/// **日志/计量下沉口 re-export**（依赖倒置：类型定义住 `owl-kernels`，实现在
/// `owl-shared`）。上层（含 `owl-shared` 自己）经本模块取类型，**不新增**对
/// `owl-kernels` 的直接依赖 —— 保持 `shared → iface → kernels` 单向边，
/// 避免 dev-dep 环导致的双份编译。
pub mod sink;
pub use sink::LogSink;
pub mod signal;

// 契约面顶层再导出(前后端共同依赖;见 contract 模块文档)
pub use contract::{
    numel, Arg, Bytes, ConnSlot, Connector, DeviceClient, Dtype, GraphId, KernelSource, LaunchMsg,
    ModelError, Shape, SwapDir, SwapPiece, VramAccount, VramSnapshot,
};
// 设备命令面(SDK ↔ server 的唯一单位;2026-10-21)
pub use command::{BatchOutcome, Command, Outcome};

/// 缓冲令牌:(id, generation) 二元组。词汇权威在 iface(A1:
/// 词汇类型归 iface;2026-09-23 从 signal 移入以断 shared(device)→cuda→iface 环)。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Token {
    pub id: u64,
    pub gen: u64,
}

/// 捕获期记录于 CaptureRecord(哨兵①),replay 前可校验存活
/// (世代校验;死亡令牌 = 结构化报错而非 Xid 盲死)。
pub type BufToken = Token;

/// 厂商后端栈家族
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackendFamily {
    Cuda,
    // Rocm(未来)
}

/// 设备描述:一卡一身份。UUID 是唯一合法标识(数字序/枚举序禁,
/// 09-19 混插对事故判例)。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceDesc {
    /// PCI 总线 UUID(如 "GPU-xxxxxxxx-…"),与卡物理身份绑定
    pub uuid: String,
    pub arch: Arch,
    /// 设备总显存(bytes)
    pub total_bytes: u64,
}

/// 设备隔离律(A5 的多卡推广,2026-09-22 裁决):
///
/// 1. **一个后端实例 = 一张卡 = 一个独立账本**。后端实现必须把全部
///    记账(预算/池/延迟释放/审计)绑定到自己的唯一设备上;
/// 2. Device 实例**禁止**在初始化后再触碰第二张卡(连查询都不行);
///    多卡编排是 ProcessGroup 层的事,Device 内不存在"跨卡"概念;
/// 3. 跨卡通信 = 每卡的 comm 出口互相握手(ProcessGroup 层),
///    通信缓冲计入各自卡的账本;
/// 4. 账本外分配(包括集合通信库的内部缓冲)按
///    backends/README.md 准入铁律处理:**NCCL 因此除名**。
///
///    内存域状态机(与 graph 治理的 GraphPhase 同律;词汇权威在此)
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MemPhase {
    /// 无图存活:延迟释放在此窗口统一归还
    #[default]
    Idle,
    /// 捕获中
    Capturing,
    /// 已实例化未定影(懒提交窗口;禁 replay,A1.2 定影协议)
    Captured,
    /// 图存活
    Live,
}

/// 内存审计计数(可归因的内存漂移)
#[derive(Debug, Default, Clone, Copy)]
pub struct MemStats {
    pub persistent_allocs: u64,
    pub scratch_allocs: u64,
    /// 图存活期被延迟释放的缓冲数
    pub deferred_frees: u64,
    /// 已归还的延迟释放数
    pub drained_frees: u64,
    /// A2.6 窄口:跨卡远端映射笔数与字节(对端显存的本地映射,本卡记账)
    pub peer_mappings: u64,
    pub peer_mapped_bytes: u64,
}

/// 可上卡值类型的 iface 侧标记(后端实现自行映射到其 driver 要求,
/// 如 cuda 的 DeviceRepr+ValidAsZeroBits)
pub trait MemValue: Send + 'static {}
impl<T: Send + 'static> MemValue for T {}

/// 设备缓冲通用契约:上层能问大小与设备指针,足够喂 kernel 与记账。
pub trait DevBuf<T>: Send {
    fn len(&self) -> usize;
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// 设备侧裸指针(kernel 发射/图捕获参数用;解引用归后端语义)
    fn device_ptr(&self) -> *mut T;
}

// ---- 显存池(A5.1 预算分解项的实体化)----

/// 池句柄(后端分配,进程内唯一)
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PoolId(pub u64);

/// 池用途:对应 A5.1 预算分解的每一行——预算表里的每一笔账
/// 都必须落到一个具名池上,没有"通用池"。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PoolKind {
    /// 模型权重驻留
    Weights,
    /// KV cache 页
    KvCache,
    /// 图捕获/replay(绑定 A1.1 graph_allowance)
    Graph,
    /// kernel 暂存(峰值按 batched_tokens 实测)
    Scratch,
    /// 通信缓冲 / cuBLAS workspace 等预登记件
    Workspace,
    /// 跨卡共享缓冲(A2.8:必须 VMM 分配,2MiB 粒度,BAR1 窗口预算内)
    PeerShared,
    /// 通用动态池(2026-09-23 用户裁决:权重/暂存合一,全部动态分配,
    /// 不再区分驻留/暂存语义;persistent/scratch 两路分配都放行)
    General,
}

/// 建池配置。bytes 即该分解项的预算数字,建池 = 预留承诺。
#[derive(Debug, Clone)]
pub struct PoolConfig {
    pub name: String,
    pub kind: PoolKind,
    /// 池容量上限(bytes)。池内分配超此限即 A5.4 违约。
    pub bytes: u64,
}

/// 池用量快照(审计/对账)
#[derive(Debug, Clone, Copy)]
pub struct PoolUsage {
    pub capacity: u64,
    pub used: u64,
    /// 生命周期峰值(漂移归因用)
    pub peak: u64,
}

#[derive(Debug, thiserror::Error)]
pub enum BackendError {
    /// A5.4:目标池容量不足——分解项超支,fail-fast
    #[error("A5.4 池 '{pool}' 耗尽:需 {needed}B,余 {available}B(容量 {capacity}B)")]
    PoolExhausted {
        pool: String,
        needed: u64,
        available: u64,
        capacity: u64,
    },
    #[error("未知池 id={0}")]
    UnknownPool(u64),
    #[error("设备初始化失败: {0}")]
    Init(String),
    #[error("分配失败({kind}, {len} 元素): {detail}")]
    AllocFailed {
        kind: &'static str,
        len: usize,
        detail: String,
    },
    #[error("拷贝失败({dir}): {detail}")]
    CopyFailed { dir: &'static str, detail: String },
    /// 生命周期律违反(charter A1.2)——架构错误
    #[error("{0}")]
    LawViolation(&'static str),
}

/// 厂商后端栈:一个硬件操作 API 家族(CUDA / ROCm / …)。
///
/// 职责仅两件:**枚举**与**打开**。不记账,不持池——账本在 Device 上。
pub trait Backend: Send + Sync + 'static {
    /// 该栈打开的设备类型(实现 Device 契约)
    type Device: Device;

    fn family(&self) -> BackendFamily;

    /// 枚举本机全部设备(按 UUID;枚举序不作为标识)
    fn enumerate(&self) -> Result<Vec<DeviceDesc>, BackendError>;

    /// 按 UUID 打开一张卡(唯一合法的打开方式)
    fn open(&self, uuid: &str) -> Result<Self::Device, BackendError>;
}

/// 设备实例:一张具体卡。账本 + 池组 + 相位机的唯一宿主(设备隔离律)。
///
/// 生命周期律(A1.2,实现者必须遵守):
/// - 池块在非 Idle 相 drop → 延迟归还,禁止立即释放;
/// - 捕获窗口内的生死由 P1-2 双路径钉住(birth-pin / park);
/// - 实现是否真的安全由各自测试兜底(iface 层提供验收用例模板)。
///   后端不透明字节缓冲的 iface 视图(blanket impl,零 dyn 开销于热路径
///   之外的 P 阶段对象上)
pub trait OpaqueDevBuf: DevBuf<u8> {
    /// 出生令牌(哨兵①:捕获期依赖记录的钥匙)
    fn token(&self) -> BufToken;
}

/// 显存池:Device 账本里的一条容量承诺(A5.1 分解表一行)。
/// **池是分配者**:`malloc` 是 P 阶段唯一分配入口;Device 只提供
/// driver 原语。上层持有池对象 = 持有"从这笔预算出账"的资格。
pub trait Pool: Send + Sync {
    /// 本池所属的设备(池↔设备归属关系类型化)
    type Dev: Device;

    /// 设备句柄(张量创建入口经池直达设备原语,调用点不再出现 Device)
    fn device(&self) -> Self::Dev;

    fn id(&self) -> PoolId;
    fn name(&self) -> &str;
    fn kind(&self) -> PoolKind;
    fn capacity(&self) -> u64;

    /// 用量快照(审计/对账;A5.3 周期调用)
    fn usage(&self) -> PoolUsage;

    // ---- 分配原语(P 阶段;2026-09-24 池去类型裁决:字节面唯一 ----
    // 池块无类型:malloc 给字节,类型/dtype 是上层张量的标注。
    // 校验顺序:池余量(A5.4)→ 全局预算(A5.4)→ 物理(按 kind 路由)。

    /// 分配:stream-ordered、清零;允许 Capturing 相创建(捕获安全)。
    fn malloc(&self, bytes: u64) -> Result<<Self::Dev as Device>::Bytes, BackendError>;

    /// host → device 写入式分配(权重装载路径),计入本池。
    /// 流序纪律(P0-3):必须走池流 async + sync,禁止 NULL 流同步拷贝。
    fn htod(&self, src: &[u8]) -> Result<<Self::Dev as Device>::Bytes, BackendError>;

    /// A2.8 跨卡共享分配:VMM(cuMemCreate,粒度取设备最小值,向上
    /// 取整),本地 RW 映射。仅接受 PoolKind::PeerShared 池。
    /// 注意:VMM 背面**不清零**,调用方负责 memset 或整块覆盖。
    ///
    /// ⚠️ **历史声明(非规范)**:见文件头注 —— 现役实现面 = `owl-cuda`
    /// 的 `PeerAlloc` 命令(TP2 施工设计 §2;单笔额度门在 server 侧)。
    fn malloc_peer_shared(&self, bytes: u64) -> Result<<Self::Dev as Device>::Bytes, BackendError>;
}

/// 设备实例:一张具体卡。账本 + 池组 + 相位机的唯一宿主(设备隔离律)。
///
/// 生命周期律(A1.2,实现者必须遵守):
/// - 池块在非 Idle 相 drop → 延迟归还,禁止立即释放;
/// - 捕获窗口内的生死由 P1-2 双路径钉住(birth-pin / park);
/// - 实现是否真的安全由各自测试兜底(iface 层提供验收用例模板)。
pub trait Device: Clone + Send + Sync + 'static {
    /// 跨卡远端映射视图(A2.6 例外通道的窄口产物;本卡账本记账)
    type Remote<T: MemValue>: DevBuf<T>;
    /// 池对象类型
    type Pool: Pool;
    /// 池块句柄(字节面;2026-09-24 池去类型裁决后唯一缓冲形态——
    /// dtype/形状是上层张量的标注,池与设备都不再感知类型)
    type Bytes: DevBuf<u8> + OpaqueDevBuf + Clone;

    /// 本实例绑定的卡(设备隔离律:Device : 卡 = 1:1)
    fn desc(&self) -> &DeviceDesc;

    fn arch(&self) -> Arch {
        self.desc().arch
    }

    // ---- 跨卡窄口(A2.6 唯一例外通道;一切映射入本卡账本)----
    //
    // ⚠️ 以下三件套均为**历史声明(非规范)**(见文件头注):现役实现面 =
    // `owl-cuda` 的 Peer* 三命令。特别注:`enable_peer_access` 在任何形态下
    // **都不得作为实现依据** —— A2.6 修正:3080 档 enable = 进程级急切映射
    // = BAR1 预算墙;唯一合法姿势 = VMM 显式授予。
    /// 开启对本卡的 P2P 访问授权(peer = 对端 Device 实例,同进程)。
    /// 对称:两卡各调一次、互为 peer。授权本身不分配显存,仅记审计。
    fn enable_peer_access(&self, peer: &Self) -> Result<(), BackendError>;

    /// 把对端 Device 上某缓冲的指针映射成本地可读写的视图。
    /// 映射字节计入本卡 `peer_mapped_bytes` 账本;返回的 Remote 在
    /// drop 时销账。ptr 的来源必须是 peer 的 DevBuf::device_ptr。
    fn map_remote<T: MemValue>(
        &self,
        peer: &DeviceDesc,
        ptr: *mut T,
        len: usize,
    ) -> Result<Self::Remote<T>, BackendError>;

    // ---- 相位(A1.2 状态机镜像;真实状态机在 graph 治理层) ----
    fn phase(&self) -> MemPhase;
    fn set_phase(&self, phase: MemPhase);

    // ---- 审计 ----
    fn stats(&self) -> MemStats;

    // ---- 显存池(A5.2:上层一切申请必须经池校验,无池外分配)----
    // 2026-09-24 用户裁决:池随设备出生(create_pool 退役)——设备构造时
    // 声明全部池;本 trait 只保留取回面。

    /// 按 id 取回池对象(重拿句柄用)
    fn pool(&self, id: PoolId) -> Result<Self::Pool, BackendError>;
}

#[cfg(test)]
mod vram_account_tests {
    use super::contract::{VramAccount, VramSnapshot};
    use std::sync::Arc;

    #[test]
    fn account_snapshot_tracks_mixed_updates() {
        let a = VramAccount::new();
        a.total_set(24 << 30);
        a.free_set(16 << 30);
        a.live_add(100);
        assert_eq!(
            a.snapshot(),
            VramSnapshot {
                total: 24 << 30,
                live: 100,
                free: 16 << 30
            }
        );
    }

    #[test]
    fn account_live_is_thread_safe_and_clamps_negative() {
        let a = Arc::new(VramAccount::new());
        let handles: Vec<_> = (0..8)
            .map(|_| {
                let a = a.clone();
                std::thread::spawn(move || {
                    for _ in 0..10_000 {
                        a.live_add(1);
                        a.live_add(-1);
                    }
                    a.live_add(7);
                })
            })
            .collect();
        for h in handles {
            h.join().expect("vram account 线程");
        }
        assert_eq!(a.live_bytes(), 56);
        a.live_add(-1_000);
        assert_eq!(a.live_bytes(), 0, "负值必须夹到 0(不返回巨大 u64)");
    }
}

// ============================================================================
// `arena_layout!` —— 复合分配（arena）的**声明式**入口（2026-12-17）
// ============================================================================
//
// 用法：
// ```ignore
// owl_iface::arena_layout! {
//     pub struct VlmTurnArena {
//         cos: F16 [rows, half] align 16 kind RowTable,
//         sin: F16 [rows, half] align 16 kind RowTable,
//         pos: F32 [rows] align 16 kind PosTable,
//     }
// }
// let a = VlmTurnArena::alloc(face, "vlm-turn").await?;   // 服务端算偏移
// kernel.arg(&a.cos.arg(Dtype::F16, 2)) …                  // 只有段号，没有偏移
// ```
//
// 为什么是宏：**字段名 = 槽语义**（写错表名编译期就错），声明与申请在同一处，
// 客户端从此不需要也不允许自己算偏移。
#[macro_export]
macro_rules! arena_layout {
    (
        $vis:vis struct $name:ident {
            $(
                $field:ident : $dtype:ident [ $($dim:expr),+ ] align $align:tt kind $kind:ident
            ),+ $(,)?
        }
    ) => {
        $vis struct $name {
            $( pub $field: $crate::contract_vocab::Segment, )+
        }

        impl $name {
            /// 段声明（顺序 = 字段声明顺序；服务端按此 bump 分配偏移）。
            pub fn decls() -> Vec<$crate::contract_vocab::SegDecl> {
                vec![
                    $(
                        $crate::contract_vocab::SegDecl::new(
                            $crate::contract::Dtype::$dtype,
                            1usize $( * $dim )+,
                            $align,
                            $crate::contract_vocab::SegKind::$kind,
                        ),
                    )+
                ]
            }

            /// 申请：一条命令 → 服务端算布局、分配、发 arena id。
            pub async fn alloc<F: $crate::contract::DeviceClient>(
                face: &mut F,
                name: &str,
            ) -> Result<Self, $crate::contract::ModelError> {
                let (arena, m) = face.alloc_layout(&Self::decls(), 0, name).await?;
                Ok(Self::from_arena(arena, &m))
            }

            /// 由服务端回执构造句柄（段号 = 声明顺序的下标）。
            pub fn from_arena(
                arena: u64,
                m: &$crate::contract_vocab::ArenaManifest,
            ) -> Self {
                let mut i: u32 = 0;
                $(
                    let $field = {
                        debug_assert!(
                            (i as usize) < m.segs.len(),
                            concat!("arena 段数少于声明：缺 ", stringify!($field))
                        );
                        $crate::contract_vocab::Segment::new(arena, i)
                    };
                    i += 1;
                )+
                let _ = i;
                Self { $( $field, )+ }
            }

            /// 段数（自证用）。
            pub const N_SEGS: usize = 0 $( + { let _ = stringify!($field); 1 } )+;
        }
    };
}

#[cfg(test)]
#[allow(dead_code)] // 宏生成的 `alloc` 供真实消费方使用，本测试只验布局与句柄构造
mod arena_macro_tests {
    use crate::contract::Dtype;
    use crate::contract_vocab::SegKind;

    crate::arena_layout! {
        struct DemoArena {
            cos: F16 [819, 32] align 16 kind RowTable,
            sin: F16 [819, 32] align 16 kind RowTable,
            pos: F32 [305] align 16 kind PosTable,
        }
    }

    /// 宏：声明 → `SegDecl[]`（元素数 = 形状乘积、dtype/kind/对齐如实）+ 段号顺序。
    #[test]
    fn macro_builds_decls_and_segments() {
        let d = DemoArena::decls();
        assert_eq!(d.len(), 3);
        assert_eq!(d.len(), DemoArena::N_SEGS);
        assert_eq!(d[0].dtype, Dtype::F16);
        assert_eq!(d[0].count, 819 * 32);
        assert_eq!(d[0].align, 16);
        assert_eq!(d[0].kind, SegKind::RowTable);
        assert_eq!(d[2].dtype, Dtype::F32);
        assert_eq!(d[2].count, 305);
        assert_eq!(d[2].kind, SegKind::PosTable);

        let m = crate::contract_vocab::layout_manifest(0, &d).expect("布局合法");
        let a = DemoArena::from_arena(7, &m);
        assert_eq!((a.cos.arena, a.cos.seg), (7, 0));
        assert_eq!(a.sin.seg, 1);
        assert_eq!(a.pos.seg, 2);
        // 句柄 → 实参：`Arg::Segment`，且 dtype/rank 随行
        match a.pos.arg(Dtype::F32, 1) {
            crate::contract_vocab::Arg::Segment {
                arena, seg, dtype, ..
            } => {
                assert_eq!((arena, seg, dtype), (7, 2, Dtype::F32));
            }
            other => panic!("应为 Segment 实参，实得 {other:?}"),
        }
    }
}
