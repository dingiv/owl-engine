//! FlashInfer paged prefill runtime(FFI 直调链路;plan/run 分离)。
//!
//! init:workspace 预钉(float 64MB + int 32MB + **ragged int 8MB**;构造期,
//! 捕获内首次初始化事故类结构性消灭)。run:plan(每形状缓存,键 = 形状七元组)
//! → run(f16/fp8kv 按名路由;视觉 ragged 臂用独立 int workspace)。

use std::collections::HashMap;

use crate::contract::{Bytes, Dtype, InvariantBox, LaunchMsg, OpError, OpId};
use crate::device::ScratchBuf;

use crate::client::flashinfer::{parse_prefill, PREFILL_FI};
use crate::family::flashinfer::{
    owl_fi_dequant_fp8_to_f16, owl_fi_prefill_plan, owl_fi_prefill_plan2, owl_fi_prefill_run,
    owl_fi_prefill_run_fp8kv, FI_FLOAT_WS_BYTES, FI_HOST_STAGING_BYTES, FI_INT_WS_BYTES,
    FI_RAGGED_INT_WS_BYTES,
};
#[cfg(any(feature = "arch-sm89", feature = "arch-sm120"))]
use crate::family::flashinfer::{
    owl_fi_prefill_plan_fp8mma, owl_fi_prefill_run_fp8mma, owl_fi_quant_f16_to_fp8,
};
use crate::registry::{FamilyGuard, KernelFamily};

type FiRunFn = unsafe extern "C" fn(
    *const std::ffi::c_void,
    *const std::ffi::c_void,
    *const std::ffi::c_void,
    *mut std::ffi::c_void,
    *mut i32,
    *mut i32,
    *mut i32,
    *mut i32,
    *const i64,
    *mut std::ffi::c_void,
    usize,
    *mut std::ffi::c_void,
    usize,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    f32,
    *const std::ffi::c_void,
    *mut std::ffi::c_void,
) -> i32;

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
struct PlanKey {
    total_rows: usize,
    /// **ctx 恒进键**(2026-10-18 定谳;原实现在这里埋了雷):
    ///
    /// 旧写法是 `ctx_total: if split { ctx } else { 0 }`,其中 `split` 读
    /// env `FI_SPLIT_KV` 且**缺省判 false**,而核侧 `owl_fi_split_kv_enabled()`
    /// **缺省判 true**(只有 `=0` 才关)⇒ **两把尺不同源**:引擎以为"ctx 无关"
    /// 而 planner 实际按 ctx 分块拆分 ⇒ 键把 ctx 抹平后,**第一次算的那张 plan
    /// (boot warmup 的 ctx=1/nb_pages=1,连 split 都无从谈起)被全生命周期复用**。
    /// 实测(单 3090 Ti,27B,fp8 池,512→32k):默认档 32k 裸 decode **38.17 ms/tok**,
    /// 与显式 `FI_SPLIT_KV=0` 档(38.13)**逐字同值** = 默认档等于"无 split 档";
    /// 正确键控(ctx 进键)后 32k **23.61 ms/tok ⇒ 1.62×**。
    ///
    /// 现口径:**不看 split 开关,ctx 一律进键**(桶化后的值,见 `plan_bucket`)。
    /// split 语义唯一来源 = 核侧 `owl_fi_split_kv_enabled()`(本侧不再复刻)。
    ctx_total: usize,
    /// **图档 plan**(`FI_CUDA_GRAPH`;见 common.h `owl_fi_cuda_graph`)
    /// —— 数组与 `padded_batch_size` 都与 eager 档不同,必须分键,否则
    /// 一次 eager 调用会把图档 plan 挤掉(mask 内容随之失配)
    graph: bool,
    t: usize,
    hq: usize,
    hkv: usize,
    hd: usize,
    page: usize,
    /// **滑窗**(−1 = 关;≥ 0 = 可见 token 数 − 1)。
    ///
    /// 为什么必须分键:上游 `scheduler.cuh` 用
    /// `effective_kv_len = min(window_left + cta_tile_q, kv_len)` 决定每序列
    /// 的 `num_chunks_kv`、`o_indptr`、`merge_indptr` 与瓦片数 —— 两个窗口
    /// 是**两张表**;不分键会让先到者覆盖后到者(静默错值)。
    window_left: i32,
    /// **plan 的 KV 元素字节**(1=fp8 / 2=f16;分键,避免两臂互相复用)
    kv_bytes: usize,
    /// **批化**(2026-11-27 M2b):序列数与逐序列 `(q 行数, KV 页数)`。
    ///
    /// 为什么页数必须进键:`int_ws` 里的调度表(每序列的 `num_chunks_kv`、
    /// `o_indptr`、`merge_indptr`)由逐序列页数决定 ⇒ 同 `ctx_total` 不同切分
    /// 是**两张不同的表**。图档(`fi_cuda_graph`)只保证 **plan15/表长度**
    /// 对切分不变(实测:R1 探针),表内容仍必须逐轮重算。
    b: usize,
    seqs: [(u32, u32); crate::contract::FI_PLAN_MAX_BATCH],
}

/// **本文件不持有任何开关状态**(2026-11-01 分层修正):族装配参数住在零门的
/// `family::flashinfer`([`FlashinferCfg`] + `configure`),**写者唯一 = 引擎装配期**。
/// 这里只是 feature 门内的读点(热路径仍是一次 relaxed load)。
/// 下面三个 `use` 别名把读面包成族内旧名,调用点零改动。
use crate::family::flashinfer as fam;

fn fi_cuda_graph() -> bool {
    fam::cuda_graph()
}

fn prefill_shadow_on() -> bool {
    fam::prefill_shadow_on()
}

fn prefill_shadow_cap() -> usize {
    fam::prefill_shadow_cap()
}

/// **plan 键归一化(纯函数;可单测)**:ctx 恒进键。
///
/// 桶化(把 ctx 上取整到桶再进键)**不在这里做** —— 值由引擎侧写进
/// 宿主标量槽(`[dispatch] fi_plan_bucket`;见 `exec/phases.rs` 的 `plan_ctx`),
/// 核侧拿到的 `call.ctx_total` 已是桶化值:单一事实源,本侧零 env。
// 结构性豁免(2026-11-02 clippy 清理):派发/契约 ABI:参数表就是调用面,拆结构体会把每个调用点变成二次装箱
#[allow(clippy::too_many_arguments)]
fn plan_key(
    total_rows: usize,
    ctx_total: usize,
    t: usize,
    hq: usize,
    hkv: usize,
    hd: usize,
    page: usize,
    graph: bool,
    kv_bytes: usize,
    seqs: &[(u32, u32)],
    window_left: i32,
) -> PlanKey {
    let b = seqs.len();
    let mut key_seqs = [(0u32, 0u32); crate::contract::FI_PLAN_MAX_BATCH];
    key_seqs[..b].copy_from_slice(seqs);
    PlanKey {
        total_rows,
        ctx_total,
        t,
        hq,
        hkv,
        hd,
        page,
        graph,
        kv_bytes,
        window_left,
        b,
        seqs: key_seqs,
    }
}

/// **图自携 plan restore** 的语义文档(实现住 `family::flashinfer`,见上)。
///
/// 语义(2026-10-18 W2 定稿;**只此一处**,不再是 env):
///   - `true`  ⇒ 捕获窗内把"本 plan 的表 → int_ws"烘成一条 memcpy 节点                (＝**图自携表**;prefill 桶图靠它);
///   - `false` ⇒ 窗内不烘 ⇒ **host 成为表的唯一权威**:引擎每次图 launch 之前                用 [`FiRuntime::plan_sync`] 走窗外路径刷当步精确表。
///
/// ⚠️ 射程曾经是错的:旧实现(env `OWL_FI_NO_PLAN_RESTORE`)为**取证档**,
/// 语义 = "关自携 ⇒ 切换后不重刷",在 `activate` 里**无条件 return** ⇒
/// 把**窗外重刷**也一起掐了 ⇒ 单图档下表永不上传(实测:输出 64 个空 token)。
/// 现口径:**只影响窗内那一烘**,窗外路径不受它管。
///
/// 读当前开关(热路径:一次 relaxed load;写者 = 引擎装配期 `configure`)
fn plan_restore() -> bool {
    fam::plan_restore()
}

impl FiRuntime {
    /// **本族身份**(族名 = 线契约名;字面量住 `family::flashinfer`,零门)
    pub const ID: OpId = OpId(crate::family::flashinfer::PREFILL_FI);

    // 本族算子表:由 `KernelSpec::FAMILY` 派生(f16 + fp8 两臂)
}

/// plan 条目(M2b,2026-10-15):一个 `PlanKey` 一份。
///
/// **为什么从"单条缓存"升级成"条目表"**:多桶(prefill 图族)共存时,int_ws
/// 是**唯一共享区** —— 每次 `owl_fi_prefill_plan` 都会把调度表 memcpy 进同一个
/// int_ws,而图里烘的是 `int_ws + offset` 指针 ⇒ "最后一个 plan"决定所有图读到
/// 什么。条目表配 `staged` 不变盒后,**图自携 plan**:回放前先把 int_ws 刷回本
/// plan 的表(窗内那次刷 = 图里一个 memcpy 节点;见 [`FiRuntime::activate`])。
struct PlanEntry {
    plan15: [i64; 15],
    /// **不变盒:plan 表快照**(共享 staging 有效前缀的冻结拷贝)。
    /// 为什么不能直接用共享 `host_staging`:plan 的 H2D 源是**同一个可变缓冲**
    /// (换形状即重写)⇒ 窗内烘该 memcpy 的回放期会读到"最后一次 plan"的内容
    /// (错调度表;设计 §4.6 那条雷的同一族)。盒 = 构造即冻结、生命周期 ≥ 图。
    staged: InvariantBox,
    /// 尾部 CTA 掩码块(P-5)+ 内容 `i < tiles`;**`None` = 无需掩码**
    /// (`padded == tiles` ⇒ 内容恒全 1 = 空操作,传 null;核侧契约允许)。
    /// 为什么与 plan 同车:掩码是 `tiles/padded` 的函数;共用一条缓冲会被换形
    /// 调用改写 ⇒ 回放旧图掩码失配 ⇒ **真行漏算**(静默错值)。
    mask: Option<ScratchBuf>,
    /// 真 tile 数(诊断/日志)
    tiles: usize,
    /// 入表序号(容量治理用;见 [`FiRuntime::evict_stale`])
    born: u64,
    /// **图归属**(该 plan 在捕获窗内被烘进图 ⇒ 掩码块/表快照被图引用 ⇒
    /// 永不可驱逐;见 [`FiRuntime::activate`])
    graph_owned: bool,
}

pub struct FiRuntime {
    float_ws: Option<ScratchBuf>,
    int_ws: Option<ScratchBuf>,
    /// **滑窗 class 的 int_ws**(`window_left >= 0` 的 plan 专用)。
    ///
    /// 为什么必须两套:plan 表(瓦片枚举/`merge_indptr`/`o_indptr`)由
    /// `effective_kv_len = min(window_left+cta_tile_q, kv_len)` 决定 ——
    /// 全窗层与滑窗层是**两张不同的表**,而核读的是 `int_ws + offset` 指针。
    /// 一张图里两类层共存 ⇒ 两套 workspace(class 由 `window_left` 符号判定)。
    /// `float_ws` 可共用:发射在流内串行,两份 plan 的 partial 偏移互不冲突。
    /// 懒分配:首个滑窗 plan 时分配;捕获窗内未分配 = 响亮拒(同 `q8`)。
    int_ws_win: Option<ScratchBuf>,
    /// 视觉塔 ragged 臂专用 int plan 表(与 paged `int_ws` 隔离;见
    /// [`FI_RAGGED_INT_WS_BYTES`] 的说明)
    ragged_int_ws: Option<ScratchBuf>,
    /// plan **共享** staging(plan 内部用;只是计量/复制的中转 —— 不要指望它
    /// 的内容在半途稳定,快照见 [`PlanEntry::staged`])
    host_staging: Vec<u8>,
    /// plan 条目表(key = 形状七元组 + 两开关位;桶数量级)
    plans: HashMap<PlanKey, PlanEntry>,
    /// **`active` = 上一次 *窗外* 显式上传的 key**(None = 未知/已失效)。
    ///
    /// ⚠️ **它不是"int_ws 现内容"的当前事实**(2026-10-17 定谳):图回放会用
    /// 窗内烘的 restore 节点把 int_ws 刷成**图自己的** plan,而那次改写 host
    /// 侧看不见 ⇒ 回放之后本字段是**旧账**。故它的唯一用途 = 窗内去重
    /// (避免同一窗烘冗余节点);**窗外调用不得凭它跳过重刷**。
    active: Option<PlanKey>,
    /// 捕获窗上升沿检测(见 `activate` 的调用点注释)
    last_capturing: bool,
    /// 入表序号发生器(容量治理)
    stamp: u64,
    /// 视觉塔 ragged 臂的 plan 缓存(键 = 形状 + cu block id；block id 单调不复用)
    plan_ragged: Option<(RaggedKey, [i64; 15])>,
    /// 视觉塔 ragged 的**规范 int32 段界**(plan 期写一次,回放期只读)
    ragged_cu: Option<ScratchBuf>,
    /// vLLM FA2 varlen 的 unpadded LSE 擦写区（`[heads, total_q] f32`；
    /// 8 MiB 覆盖视觉单图上限；见 `FA2_LSE_BYTES`）
    fa2_lse: Option<ScratchBuf>,
    /// FA2 的 int32 cu_seqlens scratch（视觉契约的 cu 是 f32；多图逐段）
    fa2_cu: Option<ScratchBuf>,
    /// FA2 cu 的上传缓存键(cu block id + 形状;同一 tower 请求逐层复用)
    fa2_key: Option<Fa2Key>,
    /// f16 shadow(K/V 各一半;按当前 ctx 页数增长,覆盖写)
    shadow: Option<ScratchBuf>,
    /// shadow 的 identity 页表(`[0,1,..,pages-1]`;让 FI 读 dense shadow)
    shadow_indices: Option<ScratchBuf>,
    /// **原生 FP8 MMA 的 Q 量化 scratch**(f16 → e4m3;arch-sm89/120 使用)
    #[cfg(any(feature = "arch-sm89", feature = "arch-sm120"))]
    q8: Option<ScratchBuf>,
}
/// 视觉塔 ragged plan 键
#[derive(Clone, Copy, PartialEq)]
struct RaggedKey {
    rows: usize,
    heads: usize,
    head_dim: usize,
    n_seq: usize,
    /// `VlmTables.cu` 的块 id(账本内单调、不复用)
    cu_id: u64,
}

/// FA2 cu 缓存键
#[derive(Clone, Copy, PartialEq)]
struct Fa2Key {
    rows: usize,
    n_seq: usize,
    heads: usize,
    head_dim: usize,
    max_context_lengthlen: usize,
    cu_id: u64,
}

/// 视觉 cu_seqlens 设备 scratch: 1024 段(`n_seq <= 1023`)
const VIS_CU_BYTES: usize = 4096;

/// plan 条目表容量软上限(超过就驱逐**非图归属**的最旧条目)
const PLAN_ENTRIES_SOFT_MAX: usize = 32;
/// 驱逐后水位(避免每次插入都驱逐)
const PLAN_ENTRIES_KEEP: usize = 16;

impl FiRuntime {
    /// plan 条目表**容量治理**:eager 路的 chunk 长逐值不同 ⇒ 键会缓慢堆积
    /// (每键 = plan15 + 表快照(~KB 主机)+ 掩码块(~百字节设备))。超过软上限
    /// 就驱逐**非图归属**的最旧条目(图引用的掩码/快照**永不动** —— 这是
    /// [`PlanEntry::graph_owned`] 的全部意义;驱逐错一个 = 回放读到已释放块)。
    fn evict_stale(&mut self) {
        if self.plans.len() <= PLAN_ENTRIES_SOFT_MAX {
            return;
        }
        let mut victims: Vec<(u64, PlanKey)> = self
            .plans
            .iter()
            .filter(|(k, e)| !e.graph_owned && Some(**k) != self.active)
            .map(|(k, e)| (e.born, *k))
            .collect();
        victims.sort_unstable_by_key(|(born, _)| *born);
        let drop_n = self.plans.len().saturating_sub(PLAN_ENTRIES_KEEP);
        for (_, k) in victims.into_iter().take(drop_n) {
            self.plans.remove(&k);
        }
    }

    /// **class → int_ws**(`window_left >= 0` = 滑窗 class)。
    ///
    /// 滑窗 class 懒分配;捕获窗内未分配 = 结构化拒(先跑 eager warmup,与
    /// `ensure_q8` 同款纪律),绝不静默拿全窗表糊弄滑窗层。
    fn int_ws_for(
        &mut self,
        window_left: i32,
        res: &mut dyn crate::device::DeviceRes,
    ) -> Result<(u64, usize), OpError> {
        if window_left >= 0 {
            if self.int_ws_win.is_none() {
                if res.capturing().unwrap_or(false) {
                    return Err(OpError::Launch {
                        op: PREFILL_FI.into(),
                        stage: crate::contract::Stage::Load,
                        detail: "滑窗 class 的 int_ws 未预留而处于捕获窗(eager warmup 必须先跑过)"
                            .into(),
                    });
                }
                self.int_ws_win = Some(res.alloc(FI_INT_WS_BYTES, "fi.int_ws_win")?);
            }
            let w = self.int_ws_win.as_ref().expect("刚分配");
            Ok((w.ptr, w.bytes))
        } else {
            let w = self.int_ws.as_ref().ok_or_else(|| OpError::Asset {
                op: PREFILL_FI.into(),
                detail: "workspace 未装配".into(),
            })?;
            Ok((w.ptr, w.bytes))
        }
    }

    /// 把 int_ws 刷成 `key` 的 plan 表(必要时)。
    ///
    /// 窗内调用 = 图里多一个 memcpy 节点 ⇒ **图自携 plan**(多桶/外部 plan
    /// 切换都不再能静默换掉它读的表);窗外调用 = 立即生效(便宜的一次 H2D)。
    fn activate(
        &mut self,
        key: PlanKey,
        res: &mut dyn crate::device::DeviceRes,
    ) -> Result<(), OpError> {
        let capturing = res.capturing().unwrap_or(false);
        // **关自携档**(2026-10-18 W2 的正式用途;原为取证档):
        //   - **窗内**:不烘 restore memcpy(⇒ 图不携带自己的表);
        //   - **窗外**:**照旧重刷**(这半边是 W3 的命脉 —— 引擎每步用
        //     `plan_sync` 走窗外路径把当步精确表刷进 int_ws;旧写法在此处
        //     也 `return`,把刷新一起掐了 ⇒ 表永不上传,实测输出 64 个空 token)。
        if !plan_restore() && capturing {
            // ⚠️ **图归属仍要登记**（2026-10-18）：本档图不带自携表，但图里烘的
            // `block_valid_mask` 指针仍可能指向本条目的掩码块（split 关时用 Rust
            // 侧那块）⇒ 条目被驱逐 = 图引用已释放块。登记 = 永不驱逐
            // （代价 = 每图常驻一条条目，数量 = 图数）。
            if let Some(e) = self.plans.get_mut(&key) {
                e.graph_owned = true;
            }
            self.active = Some(key);
            return Ok(());
        }
        // 窗内去重(同一捕获窗内同 key 只烘一个 restore 节点)。
        //
        // ⚠️ **窗外一律重刷**(`capturing == false` ⇒ 不跳过;2026-10-17 定谳):
        // 旧行为是`self.active == Some(key)` 就跳过 —— 该判据**只在窗外成立**,
        // 但**图回放会把 int_ws 刷成图自己的 plan**(窗内烘的 memcpy 节点),
        // 而 host 侧 `active` 对那次改写**不知情** ⇒ 回放之后同 key 的首次窗外
        // 调用命中旧账、跳过重刷 ⇒ 核读到**上一个图的调度表**。
        // 实测(重录档 = 1 格 + geobuckets + 同会话复用格):桶回放后的
        // **每一步 decode** 都拿桶(T=64/padded=6/tiles=6)的表当 T=1 的表用
        // ⇒ 整段 decode 崩坏(前 1 发正常 —— 因为窗后首个 decode 的 key
        // 与 boot 末次激活不同,恰好重刷过一次)。X1 对照:第 1 发只出 1 token
        // (无 decode 步)⇒ 两发都正常 ⇒ 归因闭合。
        // 代价 = 每次窗外 FI 发射多一次 ~60…600B 的 COMPUTE 流 H2D
        // (与消费它的核**同流 FIFO**;`upload_impl` 已走 Compute)。
        if self.active == Some(key) && capturing {
            return Ok(());
        }
        let int_ws = if key.window_left >= 0 {
            self.int_ws_win.as_ref()
        } else {
            self.int_ws.as_ref()
        }
        .ok_or_else(|| OpError::Asset {
            op: PREFILL_FI.into(),
            detail: "workspace 未装配".into(),
        })?;
        let entry = self.plans.get_mut(&key).ok_or_else(|| OpError::Contract {
            op: PREFILL_FI.into(),
            field: "plan",
            expect: "激活的 plan 必在条目表".into(),
            got: format!("{key:?}"),
        })?;
        if capturing {
            entry.graph_owned = true;
        }
        res.upload_invariant(int_ws.ptr, &entry.staged)?;
        self.active = Some(key);
        owl_shared::log_debug!(
            "owl-fi",
            "[plan] int_ws 激活(t={} padded={} tiles={} cap={})",
            key.t,
            entry.plan15[0].max(0),
            entry.tiles,
            capturing,
        );
        Ok(())
    }
}

impl Default for FiRuntime {
    fn default() -> Self {
        Self {
            float_ws: None,
            int_ws: None,
            int_ws_win: None,
            ragged_int_ws: None,
            host_staging: vec![0u8; FI_HOST_STAGING_BYTES],
            plans: HashMap::new(),
            active: None,
            last_capturing: false,
            stamp: 0,
            plan_ragged: None,
            ragged_cu: None,
            fa2_lse: None,
            fa2_cu: None,
            fa2_key: None,
            shadow: None,
            shadow_indices: None,
            #[cfg(any(feature = "arch-sm89", feature = "arch-sm120"))]
            q8: None,
        }
    }
}

impl KernelFamily for FiRuntime {
    fn id(&self) -> OpId {
        Self::ID
    }

    // 本族**已建表**算子(fp8 臂;f16 臂未建表 —— 它由族主名承担,
    // 见 `KernelFamily::names()` 的 id ∪ ops 律)。

    /// 构造函数:workspace 预钉(float 64MB + int 32MB + ragged int 8MB;
    /// 构造期,捕获内首次初始化事故类结构性消灭)
    fn assemble(
        res: &mut dyn crate::device::DeviceRes,
        _exec: &mut crate::device::Exec,
    ) -> Result<Box<dyn KernelFamily>, OpError> {
        let me = FiRuntime {
            float_ws: Some(res.alloc(FI_FLOAT_WS_BYTES, "fi.float_ws")?),
            int_ws: Some(res.alloc(FI_INT_WS_BYTES, "fi.int_ws")?),
            int_ws_win: None,
            ragged_int_ws: Some(res.alloc(FI_RAGGED_INT_WS_BYTES, "fi.ragged_int_ws")?),
            host_staging: vec![0u8; FI_HOST_STAGING_BYTES],
            plans: HashMap::new(),
            active: None,
            last_capturing: false,
            stamp: 0,
            plan_ragged: None,
            ragged_cu: Some(res.alloc(VIS_CU_BYTES, "fi.ragged_cu")?),
            fa2_lse: Some(res.alloc(crate::family::flashinfer::FA2_LSE_BYTES, "fa2.lse")?),
            fa2_cu: Some(res.alloc(VIS_CU_BYTES, "fa2.cu")?),
            fa2_key: None,
            shadow: None,
            shadow_indices: None,
            #[cfg(any(feature = "arch-sm89", feature = "arch-sm120"))]
            q8: None,
        };
        Ok(FamilyGuard::boxed(me))
    }

    fn run(
        &mut self,
        msg: &LaunchMsg,
        res: &mut dyn crate::device::DeviceRes,
        _exec: &mut crate::device::Exec,
    ) -> Result<Bytes, OpError> {
        // **plan 表同步虚拟算子**(2026-11-01):族内 host 调用 + int_ws 搬运,
        // 无核 —— 走同一张转发面(声明/准入/路由/记账),不再单独一条命令。
        if msg.kernel.name == crate::family::flashinfer::PLAN_SYNC_FI {
            return self.run_plan_sync(msg, res);
        }
        // 视觉塔注意力(ragged 非因果;2026-10-15)—— 独立契约,先分流
        if msg.kernel.name == crate::family::flashinfer::ATTN_RAGGED_F16 {
            return self.run_attn_ragged(msg, res);
        }
        if msg.kernel.name == crate::family::flashinfer::FA2_VARLEN_F16 {
            return self.run_fa2_varlen(msg, res);
        }
        let call = parse_prefill(msg)?;
        let r =
            |b: &crate::client::flashinfer::BlockRef| res.resolve(b.id).map(|p| p + b.byte_offset);
        let q = r(&call.q)?;
        let kc = r(&call.kc_fi)?;
        let vc = r(&call.vc)?;
        let q_cu = r(&call.q_cu)?;
        let indices = r(&call.indices)?;
        let indptr = r(&call.indptr)?;
        let last_len = r(&call.last_len)?;
        let out_ref = crate::client::flashinfer::BlockRef {
            id: call.out.id,
            byte_offset: 0,
        };
        let out_ptr = r(&out_ref)?;
        // 就地解包( locals 贯穿 plan/run;None = init 未跑,Asset 拒)
        // 注:只取 (ptr, bytes) 两个标量 —— 后面要 `self.activate(&mut self)`,
        // 持 `&self.float_ws` 的引会与它撞借用。
        let (float_ws_ptr, float_ws_bytes) = {
            let w = self.float_ws.as_ref().ok_or_else(|| OpError::Asset {
                op: PREFILL_FI.into(),
                detail: "workspace 未装配".into(),
            })?;
            (w.ptr, w.bytes)
        };
        // **class 选表**:滑窗层(`window_left >= 0`)用第二套 int_ws(懒分配;
        // plan 表随窗口收缩,与全窗表互斥 —— 见 `int_ws_win` 的字段注)。
        let (int_ws_ptr, int_ws_bytes) = self.int_ws_for(call.window_left, res)?;
        let stream = res.stream()?;
        // **prefill-only f16 shadow**:verify/decode(t=1/8)不启用(每步全 ctx
        // 反量化净亏);t>=64 覆盖主 prefill chunk,尾块仍走 fp8。
        // **仅 fp8 主池**:配置面 `validate` 已拒 `prefill_shadow && kv_dtype != "fp8"`;
        // 这里再以 `call.fp8kv` 双保险 —— f16 池的 `PREFILL_FI` 绝不应触发。
        let shadow =
            prefill_shadow_on() && call.fp8kv && call.t >= 64 && !res.capturing().unwrap_or(false);

        // plan(host,每形状一次;键 = 形状七元组 + **桶化 ctx**)
        let kv_bytes = if shadow || !call.fp8kv { 2 } else { 1 };
        // **批化(2026-11-27 M2b)**:`q_cu` 的长度就是 `b+1`(varlen 契约,
        // 块账长权威)⇒ batch 不必新增槽。这里只解出 `b`,逐序列的行数/页数
        // 对 run 路径**不可读**(在设备上)
        // ⇒ `run` 侧建的 plan 是**形状档**(每序列按 `ceil(ctx/b)` 均分上界),
        // 它只在捕获 warmup 时生效;当步精确表恒由 `plan_sync` 窗外刷入。
        // 该拆分能成立的前提 = 图不烘 table restore(宿主权威档) —— 否则
        // 回放会读到一张"均分 fake 页数"的表 ⇒ 静默错值。故此立硬门。
        let b = {
            let bytes = res.resolve_len(call.q_cu.id)?;
            if bytes == 0 || bytes % 4 != 0 {
                return Err(OpError::Contract {
                    op: PREFILL_FI.into(),
                    field: "q_cu.bytes",
                    expect: ">0 且 4 字节对齐(u32 varlen 端点)".into(),
                    got: format!("{bytes}"),
                });
            }
            bytes / 4 - 1
        };
        if b == 0 {
            return Err(OpError::Contract {
                op: PREFILL_FI.into(),
                field: "q_cu",
                expect: "至少 [0, rows](b+1 ≥ 2 项)".into(),
                got: "1 项".into(),
            });
        }
        if b > 1 {
            // 逐序列页数在设备上 ⇒ 本侧只能均分上界;表内容必须由宿主刷。
            if plan_restore() {
                return Err(OpError::Contract {
                    op: PREFILL_FI.into(),
                    field: "plan.batch",
                    expect: "b>1 需要宿主权威档(图不烘 table restore):\
                             否则回放用均分上界表 ⇒ 静默错值(置 [kernel] fi_plan 非 baked)"
                        .into(),
                    got: format!("b={b} plan_restore=true"),
                });
            }
            let seqs_b = res.resolve_len(call.indptr.id)? / 4;
            let seqs_ll = res.resolve_len(call.last_len.id)? / 4;
            if seqs_b != b + 1 || seqs_ll != b {
                return Err(OpError::Contract {
                    op: PREFILL_FI.into(),
                    field: "q_cu/indptr/last_len",
                    expect: format!("b+1={} / b+1={} / b={} 项", b + 1, b + 1, b),
                    got: format!("{} / {seqs_b} / {seqs_ll} 项", b + 1),
                });
            }
        }
        // 均分上界(仅 `b>1` 且仅作 plan 形状;`b=1` 恒真值)
        let base_pages = (call.ctx_total.div_ceil(call.page.max(1)) / b).max(1) as u32;
        let base_rows = (call.total_rows / b).max(1) as u32;
        let mut plan_seqs = [(0u32, 0u32); crate::contract::FI_PLAN_MAX_BATCH];
        for slot in plan_seqs
            .iter_mut()
            .take(b.min(crate::contract::FI_PLAN_MAX_BATCH))
        {
            *slot = (base_rows, base_pages);
        }
        let geom = FiPlanGeom {
            total_rows: call.total_rows,
            t: call.t,
            hq: call.hq,
            hkv: call.hkv,
            hd: call.hd,
            page: call.page,
            window_left: call.window_left,
            seqs: plan_seqs,
            b,
        };
        let key = plan_key(
            call.total_rows,
            call.ctx_total,
            call.t,
            call.hq,
            call.hkv,
            call.hd,
            call.page,
            fi_cuda_graph(),
            kv_bytes,
            geom.seq_slice(),
            call.window_left,
        );
        // ⚠️ **plan 必须在捕获窗之外算**(2026-10-14 实测 + 结构性守卫;自
        // `feat/prefill-graph` 合入)。
        //
        // 事实(本机实测,`cudaStreamCaptureModeGlobal`,sm_86):
        // `cudaMemcpyAsync` 的 **H2D/D2H × pinned/pageable 四组合全部可被捕获**
        // (各成 1 个 memcpy 节点,回放 3 次值正确);不可捕获的只有**同步**
        // `cudaMemcpy` 与 `cudaMalloc/Free`。⇒ plan 内部的
        // `cudaMemcpyAsync(int_ws ← page_locked staging)` **会被烘进图**,而
        // `host_staging` 是**可变**缓冲(换形状会重写)—— 一旦 plan 在窗内算,
        // 图里就留下"从可变 host 缓冲拷贝"的节点,回放期取**当时**的内容
        // ⇒ 错调度表/越界,且**不报错**。
        //
        // 现状为何没炸:图捕获前有一次 warmup eager(`GraphPlan::plan`),plan 已
        // 缓存 ⇒ 捕获期不重算。但那是"时序恰好",不是不变量 —— 故此处立硬门:
        // 捕获期若 plan 未命中,**结构化拒**(→ 上层 `Ok(None)` → eager 原路),
        // 不静默、不把错节点烘进图。
        // (更强做法:每形状一份独立 staging 缓冲 ⇒ 节点源恒定;待有需求再上。)
        // **计划块**(抽出成 `ensure_plan` —— 单一事实源;`plan_sync` 同用)
        self.ensure_plan(
            &geom,
            call.ctx_total,
            res,
            (float_ws_ptr, float_ws_bytes),
            (int_ws_ptr, int_ws_bytes),
            &stream,
            &msg.kernel.name,
            kv_bytes,
            call.fp8mma && !shadow,
        )?;
        // ── int_ws 激活(多 plan 共存;M2b 2026-10-15)──
        //
        // 窗内那次激活 = 图里一个 memcpy 节点 ⇒**图自携 plan**(多桶共存/
        // 外部换形都不再能把图读的表换掉)。窗上升沿必须强制重激活:上一次
        // 窗内烘过之后,int_ws 可能已被窗外调用刷成别的 plan,而**本窗的首个
        // FI 调用**是唯一能再把它写进图的位置(窗内后续调用会命中 active).
        let capturing = res.capturing().unwrap_or(false);
        if capturing && !self.last_capturing {
            self.active = None;
        }
        self.last_capturing = capturing;
        self.activate(key, res)?;
        let (plan15, mask_ptr) = {
            let e = self.plans.get(&key).ok_or_else(|| OpError::Contract {
                op: PREFILL_FI.into(),
                field: "plan",
                expect: "条目刚插入/命中".into(),
                got: format!("{key:?}"),
            })?;
            (e.plan15, e.mask.as_ref().map(|m| m.ptr).unwrap_or(0))
        };

        // **f16 shadow**:先把当前 ctx 的物理页一次性反量化到 dense f16
        // (identity 页表),再走 f16 臂。失败 = 结构化拒,不静默回落。
        let (run, q_run, kc_run, vc_run, indices_run) = if shadow {
            let pages = call.ctx_total.div_ceil(call.page.max(1)).max(1);
            let (sk, sv, sidx) = self.ensure_shadow(res, pages, call.page, call.hkv, call.hd)?;
            let rc = unsafe {
                owl_fi_dequant_fp8_to_f16(
                    kc as *const std::ffi::c_void,
                    vc as *const std::ffi::c_void,
                    sk as *mut std::ffi::c_void,
                    sv as *mut std::ffi::c_void,
                    indices as *const i32,
                    pages as i32,
                    call.hkv as i32,
                    call.hd as i32,
                    call.page as i32,
                    stream.cu_stream() as *mut std::ffi::c_void,
                )
            };
            if rc != 0 {
                return Err(OpError::Launch {
                    op: msg.kernel.name.clone(),
                    stage: crate::contract::Stage::Compute,
                    detail: format!("fi shadow dequant err {rc}(pages={pages})"),
                });
            }
            (owl_fi_prefill_run as FiRunFn, q, sk, sv, sidx)
        } else if call.fp8mma {
            #[cfg(any(feature = "arch-sm89", feature = "arch-sm120"))]
            {
                // 40 系原生 FP8 MMA：Q 先 f16→e4m3（scale=1.0；qk-norm 后 RMS≈1）。
                let n = call
                    .total_rows
                    .checked_mul(call.hq)
                    .and_then(|v| v.checked_mul(call.hd))
                    .ok_or_else(|| OpError::Contract {
                        op: PREFILL_FI.into(),
                        field: "q8.elems",
                        expect: "total_rows*hq*hd 不溢出".into(),
                        got: format!("rows={} hq={} hd={}", call.total_rows, call.hq, call.hd),
                    })?;
                let q8 = self.ensure_q8(res, n)?;
                let rc = unsafe {
                    owl_fi_quant_f16_to_fp8(
                        q as *const std::ffi::c_void,
                        q8 as *mut std::ffi::c_void,
                        n as i64,
                        stream.cu_stream() as *mut std::ffi::c_void,
                    )
                };
                if rc != 0 {
                    return Err(OpError::Launch {
                        op: msg.kernel.name.clone(),
                        stage: crate::contract::Stage::Compute,
                        detail: format!("fi native Q quant err {rc}(n={n})"),
                    });
                }
                (owl_fi_prefill_run_fp8mma as FiRunFn, q8, kc, vc, indices)
            }
            #[cfg(not(any(feature = "arch-sm89", feature = "arch-sm120")))]
            {
                return Err(OpError::Launch {
                    op: msg.kernel.name.clone(),
                    stage: crate::contract::Stage::Load,
                    detail: "KernelPick 选了原生 FP8 MMA，但本二进制未编 arch-sm89/120".into(),
                });
            }
        } else if call.fp8kv {
            (owl_fi_prefill_run_fp8kv as FiRunFn, q, kc, vc, indices)
        } else {
            (owl_fi_prefill_run as FiRunFn, q, kc, vc, indices)
        };
        // 家族面入账(A13 补漏):FlashInfer = **直连 FFI 发射**(plan/run 均不经
        // `Exec::launch`),账上本无痕;ptrs = q/kc/vc/out 四块地址。
        res.note_device(
            "fam_ffi_launch",
            &msg.kernel.name,
            0,
            &[q_run, kc_run, vc_run, out_ptr],
        );
        let rc = unsafe {
            run(
                q_run as *const std::ffi::c_void,
                kc_run as *const std::ffi::c_void,
                vc_run as *const std::ffi::c_void,
                out_ptr as *mut std::ffi::c_void,
                q_cu as *mut i32,
                indices_run as *mut i32,
                indptr as *mut i32,
                last_len as *mut i32,
                plan15.as_ptr(),
                int_ws_ptr as *mut std::ffi::c_void,
                int_ws_bytes,
                float_ws_ptr as *mut std::ffi::c_void,
                float_ws_bytes,
                b as i32, // batch(varlen 段数;b=1 = 历史单序列)
                call.hq as i32,
                call.hkv as i32,
                call.hd as i32,
                call.page as i32,
                call.total_rows as i32,
                call.window_left,
                call.sm_scale,
                mask_ptr as *const std::ffi::c_void,
                stream.cu_stream() as *mut std::ffi::c_void,
            )
        };
        if rc != 0 {
            return Err(OpError::Launch {
                op: msg.kernel.name.clone(),
                stage: crate::contract::Stage::Compute,
                detail: format!("run err {rc}"),
            });
        }
        Ok(Bytes::new(call.out.id, msg.out_elems, Dtype::F16, 2))
    }
}

// ============================================================================
// 视觉塔注意力:ragged **非因果** prefill(FlashInfer FA2 家族;2026-10-15)
// ============================================================================

impl FiRuntime {
    /// 一次调用 = 一层注意力(q/k/v [rows, heads, head_dim] f16 连续)。
    /// plan 每 (形状, cu block) 一次(窗口外;捕获期命中 ⇒ 与 paged 臂同律),单图/多图。
    fn run_attn_ragged(
        &mut self,
        msg: &LaunchMsg,
        res: &mut dyn crate::device::DeviceRes,
    ) -> Result<Bytes, OpError> {
        let call = crate::client::flashinfer::parse_attn_ragged(msg)?;
        let r =
            |b: &crate::client::flashinfer::BlockRef| res.resolve(b.id).map(|p| p + b.byte_offset);
        let q = r(&call.q)?;
        let k = r(&call.k)?;
        let v = r(&call.v)?;
        let cu_f32_addr = r(&call.cu)?; // f32 varlen 段界(视觉契约);plan 期转 int32
        let out = r(&crate::client::flashinfer::BlockRef {
            id: call.out.id,
            byte_offset: 0,
        })?;
        let float_ws = self.float_ws.as_ref().ok_or_else(|| OpError::Asset {
            op: crate::family::flashinfer::ATTN_RAGGED_F16.into(),
            detail: "workspace 未装配".into(),
        })?;
        let int_ws = self.ragged_int_ws.as_ref().ok_or_else(|| OpError::Asset {
            op: crate::family::flashinfer::ATTN_RAGGED_F16.into(),
            detail: "ragged int workspace 未装配".into(),
        })?;
        let stream = res.stream()?;
        if call.n_seq == 0 {
            return Err(OpError::Contract {
                op: crate::family::flashinfer::ATTN_RAGGED_F16.into(),
                field: "n_seq",
                expect: ">= 1(单图/多图 varlen)".into(),
                got: "0".into(),
            });
        }
        let key = RaggedKey {
            rows: call.rows,
            heads: call.heads,
            head_dim: call.head_dim,
            n_seq: call.n_seq,
            cu_id: call.cu.id,
        };
        let cu_dev_ptr = self
            .ragged_cu
            .as_ref()
            .ok_or_else(|| OpError::Asset {
                op: crate::family::flashinfer::ATTN_RAGGED_F16.into(),
                detail: "ragged cu scratch 未装配".into(),
            })?
            .ptr as *const std::ffi::c_void;
        // 与 paged 臂同律:**plan 必须在捕获窗外算**(内含 H2D)
        if self
            .plan_ragged
            .as_ref()
            .map(|(k, _)| *k != key)
            .unwrap_or(true)
        {
            if res.capturing().unwrap_or(false) {
                return Err(OpError::Launch {
                    op: msg.kernel.name.clone(),
                    stage: crate::contract::Stage::Load,
                    detail: "FI ragged plan 未缓存而处于捕获窗(plan 内含 H2D)⇒ 拒捕回 eager"
                        .to_string(),
                });
            }
            let (mut plan15, mut cta_tile_q) = ([0i64; 15], 0i32);
            let cu_dev = self.ragged_cu.as_ref().ok_or_else(|| OpError::Asset {
                op: crate::family::flashinfer::ATTN_RAGGED_F16.into(),
                detail: "ragged cu scratch 未装配".into(),
            })?;
            let cu_need = (call.n_seq + 1) * 4;
            if cu_need > cu_dev.bytes {
                return Err(OpError::Contract {
                    op: crate::family::flashinfer::ATTN_RAGGED_F16.into(),
                    field: "ragged_cu",
                    expect: format!("≥ (n_seq+1)×4 = {cu_need} B"),
                    got: format!("{} B(n_seq={})", cu_dev.bytes, call.n_seq),
                });
            }
            let mut cu_raw = vec![0u8; cu_need];
            res.download(cu_f32_addr, &mut cu_raw)
                .map_err(|e| OpError::Launch {
                    op: msg.kernel.name.clone(),
                    stage: crate::contract::Stage::Load,
                    detail: format!("ragged cu download: {e}"),
                })?;
            let mut cu_host = Vec::with_capacity(call.n_seq + 1);
            for c in cu_raw.chunks_exact(4) {
                let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                if !v.is_finite() || v < 0.0 || v.fract() != 0.0 || v > call.rows as f32 {
                    return Err(OpError::Contract {
                        op: crate::family::flashinfer::ATTN_RAGGED_F16.into(),
                        field: "cu_seqlens",
                        expect: format!("0..rows={} 的整数", call.rows),
                        got: format!("{v}"),
                    });
                }
                cu_host.push(v as i32);
            }
            if cu_host.first().copied() != Some(0)
                || cu_host.last().copied() != Some(call.rows as i32)
                || cu_host.windows(2).any(|w| w[1] <= w[0])
            {
                return Err(OpError::Contract {
                    op: crate::family::flashinfer::ATTN_RAGGED_F16.into(),
                    field: "cu_seqlens",
                    expect: format!("[0, ..., {}] 严格递增", call.rows),
                    got: format!("{cu_host:?}"),
                });
            }
            let rc = unsafe {
                crate::family::flashinfer::owl_fi_attn_ragged_plan(
                    float_ws.ptr as *mut std::ffi::c_void,
                    float_ws.bytes,
                    int_ws.ptr as *mut std::ffi::c_void,
                    int_ws.bytes,
                    self.host_staging.as_mut_ptr() as *mut std::ffi::c_void,
                    self.host_staging.len(),
                    plan15.as_mut_ptr(),
                    &mut cta_tile_q,
                    cu_dev.ptr as *mut i32,
                    cu_host.as_ptr(),
                    call.n_seq as i32,
                    call.rows as i32,
                    call.heads as i32,
                    call.head_dim as i32,
                    stream.cu_stream() as *mut std::ffi::c_void,
                )
            };
            if rc != 0 {
                return Err(OpError::Launch {
                    op: msg.kernel.name.clone(),
                    stage: crate::contract::Stage::Load,
                    detail: format!(
                        "ragged plan err {rc}(rows={} n_seq={} heads={} hd={})",
                        call.rows, call.n_seq, call.heads, call.head_dim
                    ),
                });
            }
            // plan 内部的 H2D 源是共享的 `host_staging`;这里等它真正读完再允许
            // 下一次 plan 重写该缓冲(形状切换时否则会静默把旧源改写掉)。
            // 只在 plan 未命中时付一次同步,不在每层热路径。
            stream.synchronize().map_err(|e| OpError::Launch {
                op: msg.kernel.name.clone(),
                stage: crate::contract::Stage::Load,
                detail: format!("ragged plan stream sync: {e}"),
            })?;
            self.plan_ragged = Some((key, plan15));
        }
        let plan15 = self
            .plan_ragged
            .as_ref()
            .map(|(_, p)| *p)
            .expect("plan 缓存");
        res.note_device("fam_ffi_launch", &msg.kernel.name, 0, &[q, k, v, out]);
        let rc = unsafe {
            crate::family::flashinfer::owl_fi_attn_ragged_run_f16(
                q as *const std::ffi::c_void,
                k as *const std::ffi::c_void,
                v as *const std::ffi::c_void,
                cu_dev_ptr,
                out as *mut std::ffi::c_void,
                plan15.as_ptr(),
                int_ws.ptr as *mut std::ffi::c_void,
                int_ws.bytes,
                float_ws.ptr as *mut std::ffi::c_void,
                float_ws.bytes,
                call.rows as i32,
                call.heads as i32,
                call.head_dim as i32,
                call.n_seq as i32,
                call.scale,
                stream.cu_stream() as *mut std::ffi::c_void,
            )
        };
        if rc != 0 {
            return Err(OpError::Launch {
                op: msg.kernel.name.clone(),
                stage: crate::contract::Stage::Compute,
                detail: format!("ragged run err {rc}"),
            });
        }
        Ok(call.out)
    }
}

#[cfg(test)]
mod plan_key_tests {
    use super::plan_key;

    /// **P-1 改写为 ctx 恒分键(2026-10-18)**:桶化前 ctx 每变一次 = 一条 plan
    /// (实测 32k 单请求 186 次重算);桶化后只跨桶才新键。图档位单列。
    #[test]
    fn ctx_always_enters_key_before_bucketing() {
        let k = |rows: usize, ctx: usize, graph: bool| {
            let seqs = [(rows as u32, ctx.div_ceil(32) as u32)];
            plan_key(rows, ctx, rows, 24, 4, 256, 32, graph, 1, &seqs, -1)
        };
        assert_ne!(
            k(512, 512, true),
            k(512, 2048, true),
            "ctx 必须分键(桶化由引擎侧做)"
        );
        // 图档位:同形状不同档 ⇒ 不同键(数组与 padded_batch_size 都不同)
        assert_ne!(k(512, 0, false), k(512, 0, true));
        // 形状位:行数/页 仍分键
        assert_ne!(k(512, 0, true), k(511, 0, true));
        // **批化(2026-11-27 M2b)**:同 `ctx_total`、不同逐序列切分 = 两张表
        // (每序列 num_chunks_kv / o_indptr / merge_indptr 都不同)⇒ 必须分键
        let b1 = [(8u32, 4u32)];
        let b2 = [(8u32, 4u32), (8u32, 6u32)];
        let b2_alt = [(8u32, 3u32), (8u32, 7u32)];
        assert_ne!(
            plan_key(16, 200, 16, 24, 4, 256, 32, true, 1, &b1, -1),
            plan_key(16, 200, 16, 24, 4, 256, 32, true, 1, &b2, -1),
            "序列数必须分键"
        );
        assert_ne!(
            plan_key(16, 200, 16, 24, 4, 256, 32, true, 1, &b2_alt, -1),
            plan_key(16, 200, 16, 24, 4, 256, 32, true, 1, &b2, -1),
            "逐序列页数必须分键(同和不同切分)"
        );
        let one = [(512u32, 1u32)];
        assert_ne!(
            plan_key(512, 0, 512, 24, 4, 256, 32, true, 1, &one, -1),
            plan_key(512, 0, 512, 24, 4, 256, 64, true, 1, &one, -1),
            "page 必须分键"
        );
        assert_ne!(
            plan_key(512, 0, 512, 24, 4, 256, 32, true, 1, &one, -1),
            plan_key(512, 0, 512, 24, 4, 256, 32, true, 2, &one, -1),
            "KV 元素字节必须分键(fp8/f16 plan 不可互吃)"
        );
        // **滑窗必须分键**(2026-12-03):`effective_kv_len` 收缩 ⇒ num_chunks_kv /
        // merge_indptr / o_indptr 全不同;互相复用 = 静默错值。
        assert_ne!(
            plan_key(1, 32768, 1, 24, 4, 256, 32, true, 1, &[(1u32, 1024u32)], -1),
            plan_key(
                1,
                32768,
                1,
                24,
                4,
                256,
                32,
                true,
                1,
                &[(1u32, 1024u32)],
                511
            ),
            "window_left 必须分键"
        );
    }
}

// ============================================================================
// §3.1 **计划块**(单一事实源;`run` 与 `plan_sync` 共用)
// ============================================================================

/// FI 调用的**形状**(进 plan 键的那几维;与 `run` 的调用点同源)
#[derive(Clone, Copy, Debug)]
pub struct FiPlanGeom {
    pub total_rows: usize,
    pub t: usize,
    pub hq: usize,
    pub hkv: usize,
    pub hd: usize,
    pub page: usize,
    /// **滑窗**(−1 = 关;≥ 0 = 可见 token 数 − 1);plan 与 run 同源。
    pub window_left: i32,
    /// **逐序列 `(q 行数, KV 页数)`**;`seqs[..b]` 有效,其余必须为 0。
    /// 单序列路径只写 `[(t, ceil(ctx/page))]`(与历史口径逐字同源)。
    pub seqs: [(u32, u32); crate::contract::FI_PLAN_MAX_BATCH],
    /// 序列数(≥ 1)
    pub b: usize,
}

impl FiPlanGeom {
    /// 有效序列切片
    fn seq_slice(&self) -> &[(u32, u32)] {
        &self.seqs[..self.b.min(crate::contract::FI_PLAN_MAX_BATCH)]
    }
}

impl FiRuntime {
    /// **确保 (geom, ctx) 的 plan 在场**(未命中则调 planner + 建掩码 + 冻结表快照)。
    ///
    /// 抽出来的理由(2026-10-18 W3):**表刷新**要能独立于"发射"发生 ——
    /// FI 核进捕获图后,`run` 在回放期不再被调用,而表必须每步换成"当步精确
    /// ctx"那张(否则运行期 chunk 数 ≠ 表里工作项数 ⇒ partial 行 stride 错,
    /// 实测:输出 64 个空 token)。
    // 结构性豁免(2026-11-02 clippy 清理):派发/契约 ABI:参数表就是调用面,拆结构体会把每个调用点变成二次装箱
    #[allow(clippy::too_many_arguments)]
    fn ensure_plan(
        &mut self,
        geom: &FiPlanGeom,
        ctx_total: usize,
        res: &mut dyn crate::device::DeviceRes,
        float_ws: (u64, usize),
        int_ws: (u64, usize),
        stream: &std::sync::Arc<cudarc::driver::CudaStream>,
        op_name: &str,
        kv_bytes: usize,
        fp8mma: bool,
    ) -> Result<(), OpError> {
        let key = plan_key(
            geom.total_rows,
            ctx_total,
            geom.t,
            geom.hq,
            geom.hkv,
            geom.hd,
            geom.page,
            fi_cuda_graph(),
            kv_bytes,
            geom.seq_slice(),
            geom.window_left,
        );
        if self.plans.contains_key(&key) {
            return Ok(());
        }
        if res.capturing().unwrap_or(false) {
            return Err(OpError::Launch {
                op: op_name.to_string(),
                stage: crate::contract::Stage::Load,
                detail: "FI plan 未缓存而处于捕获窗:plan 内含 H2D(可被捕获),\
                         必须在窗口外算 —— 拒捕回 eager"
                    .to_string(),
            });
        }
        // ⚠️ **kv_indptr 是 page 级**(2026-10-15 V1 定谳)—— plan 这套数组
        // (`kv_len_arr` → `effective_kv_len_arr` → `num_chunks_kv` → 二分搜索的
        // `min_kv_chunk_size = 128/page`)整体按 **页** 计量;而核侧的
        // `paged_kv.indptr` 也是页级 ⇒ 两侧同尺。此前传 token 级([0, ctx_total])
        // ⇒ split 档 plan 算出 34 chunk、核按 2912 token/chunk 算 2 ⇒ partial
        // 行的 `o_stride_n` 缩放与 `merge_indptr` 口径打架 ⇒ 除第 0 行全零
        // (实测 T=8/ctx=3072:零值 43008/49152)。split 关时该数组不参与任何
        // 决策(plan 与 ctx 无关),所以这个单位错一直隐身。
        //
        // **批化(2026-11-27 M2b)**:两数组都变成 `b+1` 项的前缀和 —— 行数与
        // 页数**逐序列**给(plan 的 `num_chunks_kv` 是每序列各自的,不是均值)。
        let seqs = geom.seq_slice();
        let b = seqs.len();
        let rows_sum: usize = seqs.iter().map(|&(r, _)| r as usize).sum();
        if b == 0 || rows_sum != geom.total_rows {
            return Err(OpError::Contract {
                op: PREFILL_FI.into(),
                field: "plan.seqs",
                expect: format!("b ≥ 1 且 Σrows = total_rows({})", geom.total_rows),
                got: format!("{:?}", seqs),
            });
        }
        if seqs.iter().any(|&(r, p)| r == 0 || p == 0) {
            return Err(OpError::Contract {
                op: PREFILL_FI.into(),
                field: "plan.seqs",
                expect: "每序列 rows ≥ 1 且 pages ≥ 1(零项 = zombie 序列)".into(),
                got: format!("{:?}", seqs),
            });
        }
        let mut qo_indptr = Vec::with_capacity(b + 1);
        let mut kv_indptr = Vec::with_capacity(b + 1);
        qo_indptr.push(0i32);
        kv_indptr.push(0i32);
        for (i, &(rows, pages)) in seqs.iter().enumerate() {
            qo_indptr.push(qo_indptr[i] + rows as i32);
            kv_indptr.push(kv_indptr[i] + pages as i32);
        }
        // ⚙ 诊断(level=debug 或 tag `owl-fi`):plan 重算时的**本轮** ctx_total
        // (宿主标量槽是否真按步送到 —— piecewise 断点面取证)。
        // 2026-10-21:原 `[probes] fi_debug` 纯打印开关退役 → 可见性交给日志门。
        owl_shared::log_debug!(
            "owl-fi",
            "[fi-plan] ctx_total={} nb_pages={} T={} page={} b={}",
            ctx_total,
            kv_indptr[b],
            geom.total_rows,
            geom.page,
            b
        );
        let (mut plan15, mut cta_tile_q, mut split_kv) = ([0i64; 15], 0i32, 0i32);
        let mut int_bytes: usize = 0;
        let rc = unsafe {
            if kv_bytes == 2 {
                owl_fi_prefill_plan2(
                    float_ws.0 as *mut std::ffi::c_void,
                    float_ws.1,
                    int_ws.0 as *mut std::ffi::c_void,
                    int_ws.1,
                    self.host_staging.as_mut_ptr() as *mut std::ffi::c_void,
                    self.host_staging.len(),
                    plan15.as_mut_ptr(),
                    &mut cta_tile_q,
                    &mut split_kv,
                    &mut int_bytes,
                    qo_indptr.as_ptr(),
                    kv_indptr.as_ptr(),
                    geom.total_rows as i32,
                    b as i32,
                    geom.hq as i32,
                    geom.hkv as i32,
                    geom.hd as i32,
                    geom.page as i32,
                    geom.window_left,
                    kv_bytes as i32,
                    stream.cu_stream() as *mut std::ffi::c_void,
                )
            } else if fp8mma {
                #[cfg(any(feature = "arch-sm89", feature = "arch-sm120"))]
                {
                    owl_fi_prefill_plan_fp8mma(
                        float_ws.0 as *mut std::ffi::c_void,
                        float_ws.1,
                        int_ws.0 as *mut std::ffi::c_void,
                        int_ws.1,
                        self.host_staging.as_mut_ptr() as *mut std::ffi::c_void,
                        self.host_staging.len(),
                        plan15.as_mut_ptr(),
                        &mut cta_tile_q,
                        &mut split_kv,
                        &mut int_bytes,
                        qo_indptr.as_ptr(),
                        kv_indptr.as_ptr(),
                        geom.total_rows as i32,
                        b as i32,
                        geom.hq as i32,
                        geom.hkv as i32,
                        geom.hd as i32,
                        geom.page as i32,
                        geom.window_left,
                        stream.cu_stream() as *mut std::ffi::c_void,
                    )
                }
                #[cfg(not(any(feature = "arch-sm89", feature = "arch-sm120")))]
                {
                    unreachable!("kv_bytes=1 + non-sm89 不走原生 FP8 plan")
                }
            } else {
                owl_fi_prefill_plan(
                    float_ws.0 as *mut std::ffi::c_void,
                    float_ws.1,
                    int_ws.0 as *mut std::ffi::c_void,
                    int_ws.1,
                    self.host_staging.as_mut_ptr() as *mut std::ffi::c_void,
                    self.host_staging.len(),
                    plan15.as_mut_ptr(),
                    &mut cta_tile_q,
                    &mut split_kv,
                    &mut int_bytes,
                    qo_indptr.as_ptr(),
                    kv_indptr.as_ptr(),
                    geom.total_rows as i32,
                    b as i32,
                    geom.hq as i32,
                    geom.hkv as i32,
                    geom.hd as i32,
                    geom.page as i32,
                    geom.window_left,
                    stream.cu_stream() as *mut std::ffi::c_void,
                )
            }
        };
        if rc != 0 {
            return Err(OpError::Launch {
                op: op_name.to_string(),
                stage: crate::contract::Stage::Load,
                detail: format!(
                    "plan err {rc}(hd={} page={} T={} ctx={})",
                    geom.hd, geom.page, geom.t, ctx_total
                ),
            });
        }
        // ── **P-5:尾部 CTA 掩码**(2026-10-15;设计 §4.1c F-6/F-7/F-8)
        //
        // 图档 plan 的 `padded_batch_size = max(2·SM/hkv, tiles)` ⇒ 尾部
        // CTA 数可以远超真 tile 数(t_pad=128/3090:41 vs 12)。不掩码时
        // 它们读 plan 表的**残留表项**(行为取决于上一次 plan 写了什么 =
        // 静默);掩码后核侧 `if (!mask[bx]) return;` 立即退。
        //
        // 内容 `i < tiles` 由**本侧**算(唯一事实源 = plan15):
        //   tiles = Σ_i ceil_div(rows_i·gqa, cta_tile_q)(**逐序列求和**,与上游
        //   eager 档的 `total_num_tiles_q` 同式)。`b=1` 时退化成
        //   `ceil(total_rows·gqa/cta_tile_q)`(历史口径逐字不变)。
        // ⚠️ graph 档下本掩码**不被核消费**:`split_kv` 在 graph 档恒真,
        //   C++ 适配器会把 `block_valid_mask` 改成 `int_ws` 里 plan 自己那份
        //   (`i < new_batch_size`,随逐轮刷表更新)—— 本块只为 eager 非 split 档服务。
        let gqa = geom.hq / geom.hkv.max(1);
        let (padded, cta_tile_q) = (plan15[0].max(0) as usize, plan15[3].max(0) as usize);
        if gqa == 0 || cta_tile_q == 0 {
            return Err(OpError::Contract {
                op: PREFILL_FI.into(),
                field: "plan15",
                expect: "cta_tile_q > 0 且 gqa ≥ 1".into(),
                got: format!("gqa={gqa} cta_tile_q={cta_tile_q}"),
            });
        }
        let tiles: usize = seqs
            .iter()
            .map(|&(rows, _)| (rows as usize * gqa).div_ceil(cta_tile_q))
            .sum::<usize>()
            .max(1);
        // **掩码按需分配**(2026-10-18):`padded > tiles` 才需要(split 档 /
        // 图档真会派超出真 tile 数的 CTA);`padded == tiles` 时 mask 内容
        // 恒全 1 = 空操作 ⇒ 传 null(核侧契约:null = 不用掩码)。
        // 旧写法无条件每 plan 分配一块(进 append-only scratch 账本、
        // 永不释放)⇒ 桶化后每个跨桶都多一笔设备分配 + 一次线性扫描。
        let mask = if padded > tiles {
            let mask = res.alloc(padded.max(1), "fi.mask")?;
            let mut m = vec![0u8; padded.max(1)];
            for (i, v) in m.iter_mut().enumerate() {
                *v = u8::from(i < tiles);
            }
            res.upload(mask.ptr, &m)?;
            Some(mask)
        } else {
            None
        };
        if padded > tiles {
            owl_shared::log_debug!(
                "owl-fi",
                "[mask] 图档 plan:T={} ctx={} padded={} tiles={} ⇒ 掩 {} 个尾部 CTA",
                geom.t,
                ctx_total,
                padded,
                tiles,
                padded - tiles
            );
        }
        // 不变盒快照(plan 表有效前缀;源 = 共享 staging —— 只在此刻拷一次,
        // 此后 int_ws 的每次重刷都从盒子来,见 activate)
        if int_bytes == 0 || int_bytes > self.host_staging.len() {
            return Err(OpError::Contract {
                op: PREFILL_FI.into(),
                field: "int_bytes",
                expect: format!("1..={}(plan 表有效长度)", self.host_staging.len()),
                got: format!("{int_bytes}"),
            });
        }
        let staged = InvariantBox::freeze(self.host_staging[..int_bytes].to_vec());
        let born = self.stamp;
        self.stamp += 1;
        self.plans.insert(
            key,
            PlanEntry {
                plan15,
                staged,
                mask,
                tiles,
                born,
                graph_owned: false,
            },
        );
        // ⚠️ **不再信任 C++ 侧那次写**(2026-10-17):`owl_fi_prefill_plan` 的
        // `int_ws ← page_locked staging` memcpy 在**C++ 适配器内部**发起
        // (自有/NULL 流),与本 server 的 COMPUTE 流**无跨流序**;而 FI 核
        // 在 COMPUTE 流 —— H2D 流繁忙时核可能读到**未落地的调度表**
        // (实测:同格复用档 decode 中段分叉;纯栅栏即愈的同一族)。
        // ⇒ 认知置空:紧接着的 `activate` 会从**冻结盒**在本侧(COMPUTE 流)
        // 重刷一遍 —— 与消费它的核**同流 FIFO**,结构性有序。
        self.active = None;
        self.evict_stale();
        Ok(())
    }

    /// **prefill f16 shadow**:按当前 ctx 页数分配/复用 K+V f16 scratch
    /// 与 identity 页表。返回 `(k_ptr, v_ptr, indices_ptr)`。
    ///
    /// shadow 是**覆盖写**的每层 staging,不跨层/跨轮保留;长度 O(ctx),
    /// 但只有 1 层(16 层共用),262k/rank ≈ 512MiB。
    fn ensure_shadow(
        &mut self,
        res: &mut dyn crate::device::DeviceRes,
        pages: usize,
        page: usize,
        hkv: usize,
        hd: usize,
    ) -> Result<(u64, u64, u64), OpError> {
        let per_page = page
            .checked_mul(hkv)
            .and_then(|v| v.checked_mul(hd))
            .and_then(|v| v.checked_mul(2)) // f16
            .ok_or_else(|| OpError::Contract {
                op: PREFILL_FI.into(),
                field: "shadow.geom",
                expect: "page*hkv*hd*2 不溢出".into(),
                got: format!("page={page} hkv={hkv} hd={hd}"),
            })?;
        // **固定 cap**:cap_tokens=0 时退回按当前 ctx 增长(探针/未配置);
        // 生产 boot 期下发 max_context_length ⇒ 首层就按最大 ctx 预留,池后期变满也不再扩容。
        let cap_tokens = prefill_shadow_cap();
        let cap_pages = if cap_tokens == 0 {
            0
        } else {
            cap_tokens.div_ceil(page.max(1))
        };
        if cap_pages != 0 && pages > cap_pages {
            return Err(OpError::Contract {
                op: PREFILL_FI.into(),
                field: "shadow.ctx",
                expect: format!("ctx 页数 {pages} ≤ cap {cap_pages}(tokens={cap_tokens})"),
                got: format!("page={page} ctx_pages={pages}"),
            });
        }
        let want_pages = pages.max(cap_pages);
        let k_bytes = want_pages
            .checked_mul(per_page)
            .ok_or_else(|| OpError::Contract {
                op: PREFILL_FI.into(),
                field: "shadow.bytes",
                expect: "pages*per_page 不溢出".into(),
                got: format!("pages={want_pages} per_page={per_page}"),
            })?;
        let total = k_bytes.checked_mul(2).ok_or_else(|| OpError::Contract {
            op: PREFILL_FI.into(),
            field: "shadow.bytes",
            expect: "2*K 不溢出".into(),
            got: format!("k_bytes={k_bytes}"),
        })?;
        if pages == 0 || k_bytes == 0 {
            return Err(OpError::Contract {
                op: PREFILL_FI.into(),
                field: "shadow",
                expect: "pages>0 且 K/V 字节>0".into(),
                got: format!("pages={pages} k_bytes={k_bytes}"),
            });
        }
        if self
            .shadow
            .as_ref()
            .map(|b| b.bytes < total)
            .unwrap_or(true)
        {
            let sb = res.alloc(total, "fi.prefill_shadow")?;
            owl_shared::log_info!(
                "kernels",
                "FI prefill shadow 预留: {} MiB/rank(cap={} tok, {} 页, page={}, hkv={}, hd={})",
                total / (1024 * 1024),
                cap_tokens,
                want_pages,
                page,
                hkv,
                hd
            );
            self.shadow = Some(sb);
        }
        let need_idx = want_pages * 4;
        if self
            .shadow_indices
            .as_ref()
            .map(|b| b.bytes < need_idx)
            .unwrap_or(true)
        {
            let sb = res.alloc(need_idx, "fi.prefill_shadow_idx")?;
            let mut bytes = Vec::with_capacity(need_idx);
            for i in 0..want_pages {
                bytes.extend_from_slice(&(i as i32).to_le_bytes());
            }
            res.upload(sb.ptr, &bytes)?;
            self.shadow_indices = Some(sb);
        }
        let base = self
            .shadow
            .as_ref()
            .ok_or_else(|| OpError::Asset {
                op: PREFILL_FI.into(),
                detail: "shadow 未装配".into(),
            })?
            .ptr;
        let idx = self
            .shadow_indices
            .as_ref()
            .ok_or_else(|| OpError::Asset {
                op: PREFILL_FI.into(),
                detail: "shadow identity 表未装配".into(),
            })?
            .ptr;
        Ok((base, base + k_bytes as u64, idx))
    }

    /// **原生 FP8 MMA 的 Q8 scratch**:按当前 q 元素数分配/复用。
    /// 捕获窗内未预留 ⇒ 结构化拒（不在图里做 cudaMalloc）。
    #[cfg(any(feature = "arch-sm89", feature = "arch-sm120"))]
    fn ensure_q8(
        &mut self,
        res: &mut dyn crate::device::DeviceRes,
        bytes: usize,
    ) -> Result<u64, OpError> {
        if bytes == 0 || bytes % 4 != 0 {
            return Err(OpError::Contract {
                op: PREFILL_FI.into(),
                field: "q8.bytes",
                expect: ">0 且 4 字节对齐(e4m3 打包)".into(),
                got: format!("{bytes}"),
            });
        }
        if let Some(b) = self.q8.as_ref().filter(|b| b.bytes >= bytes) {
            return Ok(b.ptr);
        }
        if res.capturing()? {
            return Err(OpError::Launch {
                op: PREFILL_FI.into(),
                stage: crate::contract::Stage::Load,
                detail: "Q8 scratch 未预留而处于捕获窗(eager warmup 必须先跑过)".into(),
            });
        }
        let sb = res.alloc(bytes, "fi.q8")?;
        self.q8 = Some(sb);
        Ok(sb.ptr)
    }

    /// **plan 表同步**(W3):保证 (geom, ctx) 的 plan 在场,并把它的表刷进
    /// `int_ws`(窗外路径 ⇒ `activate` 必刷)。**调用方 = 引擎**(每步图 launch
    /// 之前),用于"FI 核在图内 + 图不烘 restore"的档。
    pub fn plan_sync(
        &mut self,
        geom: &FiPlanGeom,
        ctx_total: usize,
        res: &mut dyn crate::device::DeviceRes,
    ) -> Result<(), OpError> {
        let float_ws = self.float_ws.as_ref().ok_or_else(|| OpError::Asset {
            op: PREFILL_FI.into(),
            detail: "workspace 未装配(float)".into(),
        })?;
        let (fp, fb) = (float_ws.ptr, float_ws.bytes);
        // 窗 class 选表(滑窗 plan 与全窗 plan 的 int_ws 是两套)
        let (ip, ib) = self.int_ws_for(geom.window_left, res)?;
        let stream = res.stream()?;
        self.ensure_plan(
            geom,
            ctx_total,
            res,
            (fp, fb),
            (ip, ib),
            &stream,
            "plan-sync",
            1,
            fam::fp8_native(),
        )?;
        let key = plan_key(
            geom.total_rows,
            ctx_total,
            geom.t,
            geom.hq,
            geom.hkv,
            geom.hd,
            geom.page,
            fi_cuda_graph(),
            1,
            geom.seq_slice(),
            geom.window_left,
        );
        self.activate(key, res)
    }

    /// **虚拟算子 `flashinfer_fi_plan_sync` 的 run**:解析槽序 → 调
    /// [`Self::plan_sync`] → 回执哑输出块句柄。
    ///
    /// 槽序 = `[O out, sz t, sz ctx_total, sz hq, sz hkv, sz hd, sz page,
    /// sz window_left, sz b, sz seq0..seq7]`(权威 = 客户端构造器
    /// `family::flashinfer::plan_sync_msg`;plan 侧按名取槽)。
    ///
    /// `seq<i>` = `(页数 << 32) | 行数`。**尾部未用项必须为 0**:脏尾 = 声明
    /// 了却不用 = 两张尺子,直接结构化拒。
    fn run_plan_sync(
        &mut self,
        msg: &LaunchMsg,
        res: &mut dyn crate::device::DeviceRes,
    ) -> Result<Bytes, OpError> {
        let s = crate::client::NamedSlots::new(msg)?;
        let out = s.out_block("out", msg.out_elems)?;
        let t = s.u64("t")? as usize;
        let ctx_total = s.u64("ctx_total")? as usize;
        let b = s.u64("b")? as usize;
        if b == 0 || b > crate::contract::FI_PLAN_MAX_BATCH {
            return Err(OpError::Contract {
                op: crate::family::flashinfer::PLAN_SYNC_FI.into(),
                field: "b",
                expect: format!("1..={}", crate::contract::FI_PLAN_MAX_BATCH),
                got: format!("{b}"),
            });
        }
        let mut seqs = [(0u32, 0u32); crate::contract::FI_PLAN_MAX_BATCH];
        for (i, slot) in seqs.iter_mut().enumerate() {
            let packed = s.u64(&format!("seq{i}"))?;
            let (rows, pages) = ((packed & 0xFFFF_FFFF) as u32, (packed >> 32) as u32);
            if i >= b && packed != 0 {
                return Err(OpError::Contract {
                    op: crate::family::flashinfer::PLAN_SYNC_FI.into(),
                    field: "seqs",
                    expect: format!("b={b} 之后的 seq{i} 必须为 0(脏尾)"),
                    got: format!("rows={rows} pages={pages}"),
                });
            }
            *slot = (rows, pages);
        }
        let geom = FiPlanGeom {
            total_rows: t,
            t,
            hq: s.u64("hq")? as usize,
            hkv: s.u64("hkv")? as usize,
            hd: s.u64("hd")? as usize,
            page: s.u64("page")? as usize,
            window_left: s.i32("window_left")?,
            seqs,
            b,
        };
        self.plan_sync(&geom, ctx_total, res)?;
        Ok(out)
    }
}

// ============================================================================
// 视觉塔：vLLM 原版 FA2 varlen（hd72 → kHeadDim 96）
// ============================================================================

impl FiRuntime {
    /// 一次调用 = 一层 attention。q/k/v `[rows, heads, 64|72]` f16，
    /// cu_seqlens patch 级 int32，LSE 用本 runtime 的 `fa2_lse` 擦写区。
    /// **单图/多图**：`batch=n_seq`，`cu_seqlens` 逐图；cu 按 block id 缓存上传。
    fn run_fa2_varlen(
        &mut self,
        msg: &LaunchMsg,
        res: &mut dyn crate::device::DeviceRes,
    ) -> Result<Bytes, OpError> {
        let call = crate::client::flashinfer::parse_attn_ragged(msg)?;
        if call.head_dim != 64 && call.head_dim != 72 {
            return Err(OpError::Contract {
                op: crate::family::flashinfer::FA2_VARLEN_F16.into(),
                field: "head_dim",
                expect: "64(hdim64) / 72(hdim96)".into(),
                got: format!("{}", call.head_dim),
            });
        }
        if call.n_seq == 0 {
            return Err(OpError::Contract {
                op: crate::family::flashinfer::FA2_VARLEN_F16.into(),
                field: "n_seq",
                expect: ">= 1(单图/多图 varlen)".into(),
                got: "0".into(),
            });
        }
        let r =
            |b: &crate::client::flashinfer::BlockRef| res.resolve(b.id).map(|p| p + b.byte_offset);
        let q = r(&call.q)?;
        let k = r(&call.k)?;
        let v = r(&call.v)?;
        let cu_f32_addr = r(&call.cu)?; // f32 varlen 段界;
        let out = r(&crate::client::flashinfer::BlockRef {
            id: call.out.id,
            byte_offset: 0,
        })?;
        let (lse_ptr, lse_bytes) = {
            let l = self.fa2_lse.as_ref().ok_or_else(|| OpError::Asset {
                op: crate::family::flashinfer::FA2_VARLEN_F16.into(),
                detail: "fa2.lse 擦写区未装配".into(),
            })?;
            (l.ptr, l.bytes)
        };
        let cu_scratch = self.fa2_cu.as_ref().ok_or_else(|| OpError::Asset {
            op: crate::family::flashinfer::FA2_VARLEN_F16.into(),
            detail: "fa2.cu 擦写区未装配".into(),
        })?;
        let stream = res.stream()?;
        // cu 缓存键 = cu block id(账本内单调、不复用)+ 形状。
        // 同一 tower 请求的 27 层共用一次上传;新请求的 block id 必然变化。
        let cached = self.fa2_key.filter(|k| {
            k.cu_id == call.cu.id
                && k.rows == call.rows
                && k.n_seq == call.n_seq
                && k.heads == call.heads
                && k.head_dim == call.head_dim
        });
        if cached.is_none() && res.capturing().unwrap_or(false) {
            return Err(OpError::Launch {
                op: msg.kernel.name.clone(),
                stage: crate::contract::Stage::Load,
                detail: "FA2 cu 未缓存而处于捕获窗(需 download/upload)⇒ 拒捕回 eager".into(),
            });
        }
        let max_context_lengthlen = match cached {
            Some(k) => k.max_context_lengthlen,
            None => {
                let need = (call.n_seq + 1) * 4;
                if need > cu_scratch.bytes {
                    return Err(OpError::Contract {
                        op: crate::family::flashinfer::FA2_VARLEN_F16.into(),
                        field: "fa2_cu",
                        expect: format!("≥ (n_seq+1)×4 = {need} B"),
                        got: format!("{} B(n_seq={})", cu_scratch.bytes, call.n_seq),
                    });
                }
                let mut raw = vec![0u8; need];
                res.download(cu_f32_addr, &mut raw)
                    .map_err(|e| OpError::Launch {
                        op: msg.kernel.name.clone(),
                        stage: crate::contract::Stage::Load,
                        detail: format!("fa2 cu download: {e}"),
                    })?;
                let mut cu_host = Vec::with_capacity(call.n_seq + 1);
                for c in raw.chunks_exact(4) {
                    let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                    if !v.is_finite() || v < 0.0 || v.fract() != 0.0 || v > call.rows as f32 {
                        return Err(OpError::Contract {
                            op: crate::family::flashinfer::FA2_VARLEN_F16.into(),
                            field: "cu_seqlens",
                            expect: format!("0..rows={} 的整数", call.rows),
                            got: format!("{v}"),
                        });
                    }
                    cu_host.push(v as i32);
                }
                if cu_host.first().copied() != Some(0)
                    || cu_host.last().copied() != Some(call.rows as i32)
                    || cu_host.windows(2).any(|w| w[1] <= w[0])
                {
                    return Err(OpError::Contract {
                        op: crate::family::flashinfer::FA2_VARLEN_F16.into(),
                        field: "cu_seqlens",
                        expect: format!("[0, ..., {}] 严格递增", call.rows),
                        got: format!("{cu_host:?}"),
                    });
                }
                let max_context_lengthlen = cu_host
                    .windows(2)
                    .map(|w| (w[1] - w[0]) as usize)
                    .max()
                    .unwrap_or(0);
                let cu_bytes: Vec<u8> = cu_host.iter().flat_map(|v| v.to_le_bytes()).collect();
                res.upload(cu_scratch.ptr, &cu_bytes)
                    .map_err(|e| OpError::Launch {
                        op: msg.kernel.name.clone(),
                        stage: crate::contract::Stage::Load,
                        detail: format!("fa2 cu upload: {e}"),
                    })?;
                // upload 是流序异步拷贝;源是本函数栈上 `cu_bytes`。等它
                // 真正读完再返回,避免 27 层逐层复用时源已释放。
                stream.synchronize().map_err(|e| OpError::Launch {
                    op: msg.kernel.name.clone(),
                    stage: crate::contract::Stage::Load,
                    detail: format!("fa2 cu upload sync: {e}"),
                })?;
                self.fa2_key = Some(Fa2Key {
                    rows: call.rows,
                    n_seq: call.n_seq,
                    heads: call.heads,
                    head_dim: call.head_dim,
                    max_context_lengthlen,
                    cu_id: call.cu.id,
                });
                max_context_lengthlen
            }
        };
        let need = call.heads.saturating_mul(call.rows).saturating_mul(4);
        if need > lse_bytes {
            return Err(OpError::Contract {
                op: crate::family::flashinfer::FA2_VARLEN_F16.into(),
                field: "fa2_lse",
                expect: format!("≥ heads×rows×4 = {need} B"),
                got: format!("{lse_bytes} B"),
            });
        }
        res.note_device(
            "fam_ffi_launch",
            &msg.kernel.name,
            0,
            &[q, k, v, out, lse_ptr],
        );
        let rc = unsafe {
            crate::family::flashinfer::owl_fa2_varlen_fwd_f16(
                q as *const std::ffi::c_void,
                k as *const std::ffi::c_void,
                v as *const std::ffi::c_void,
                out as *mut std::ffi::c_void,
                lse_ptr as *mut f32,
                cu_scratch.ptr as *mut i32,
                call.n_seq as i32,
                call.rows as i32,
                max_context_lengthlen as i32,
                call.heads as i32,
                call.head_dim as i32,
                call.scale,
                stream.cu_stream() as *mut std::ffi::c_void,
            )
        };
        if rc != 0 {
            return Err(OpError::Launch {
                op: msg.kernel.name.clone(),
                stage: crate::contract::Stage::Compute,
                detail: format!("fa2 varlen err {rc}"),
            });
        }
        Ok(Bytes::new(call.out.id, msg.out_elems, Dtype::F16, 2))
    }
}
