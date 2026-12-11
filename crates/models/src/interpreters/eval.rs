//! 计算(推理)解释器:声明树 DAG → 后端原语调用。
//!
//! 职责(单域):`TensorOps` 树的自叶向根归约 —— 逐节点翻译为
//! alloc / lower / launch,带 CSE 备忘录(同 id 单次求值)+ 毒值落地
//! (结构化报错 + depth 归因)+ C1 维度断言。
//!
//! 变体定位:这是**计算域**解释器;装载域见 [`super::load`]
//! (Loadable::layout → Want 清单 → 分桶流水)。二者共享 face 注入
//! 形态(`owl-iface::contract::DeviceClient`)与"声明/执行分离"范式,
//! 但互不依赖 —— 新变体(图捕获回放、量化装载、其他平台)另起文件。

use crate::contract::{Bytes, Dtype, ModelError};
use crate::layers::moe::cpu_pool::{CpuJob, CpuPool, CpuShareLayer};
use crate::ops::Op;
use crate::tensor::TensorOps;
use owl_iface::command::Command as DevCommand;
use owl_iface::contract::{Arg, UpStream};
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;

use super::observe::{BlockRef, BlockStats, NodeEvent, Tap, Want};
use super::planner::BlockPool;

/// AR-2 小包上限(**按相位两档**,2026-11-27):
/// - 基线 256KiB:verify m=8 × hidden 5120 × f16 = 80KiB;
/// - **decode/spec 档抬到 384KiB**:批宽 4 的 verify 是 32 行 × 5120 × f16 =
///   **320KiB**,原 256KiB 门槛让它掉进 fp8 两核腿(`ar_stage_f8`+`ar_reduce_f8`):
///   实测 82µs/发 vs ar2@80KiB 的 23µs,且 fp8 腿会把残差流降成 fp8
///   ⇒ 宽 4 的 verify 省 ~4ms/轮、数值还更准。
/// - **prefill 保持 256KiB**:预填的 26~37 token 报文(如页边界快照切出来的
///   32-token chunk)在旧门里走 fp8;若一并放宽会**改预填数值口径**
///   (实测足以翻转模型思考前缀的分支)。判据 = `ctx.env.phase`。
const TP_AR2_MAX_BYTES: usize = 256 * 1024;
/// decode/spec 相位的 AR-2 上限(见上)。
const TP_AR2_MAX_BYTES_DECODE: usize = 384 * 1024;

/// host 小包快路上限:CE 的 3 节点(拷贝+signal+reduce)对 10KB 级包
/// 节点税 > 带宽收益;这段直接走 barrier-only fused 单核(SM 写 peer host,
/// 读 own host),覆盖 decode 10KB / verify 80KB。超过则回 CE push。
const TP_HOST_BARRIER_MAX_BYTES: usize = 128 * 1024;

/// host CE-push 的 fp8 紧凑载荷字节数(`[q n_elems B][scales ng×f16]`)。
///
/// 与 `cu/comm/ar_stage.cu` 的 `OWL_AR_FP8_SC_OFF` 同式:尺度区从**偶对齐**
/// 的元素字节偏移开始;本函数只用于 CE 搬运长度,不重写核内布局。
fn host_f8_compact_bytes(n_bytes: usize, dtype: Dtype) -> Result<usize, ModelError> {
    let w = dtype.size_bytes();
    if !matches!(dtype, Dtype::F16 | Dtype::BF16) || w == 0 {
        return Err(ModelError::Msg(format!(
            "host CE fp8: 载荷 dtype 必须是 F16/BF16(实得 {dtype:?})"
        )));
    }
    let n = n_bytes / w;
    let sc_off = (n + 1) & !1;
    let ng = n.div_ceil(64);
    let total = sc_off
        .checked_add(ng * 2)
        .ok_or_else(|| ModelError::Msg(format!("host CE fp8: 紧凑长度溢出(n={n}, ng={ng})")))?;
    if total > n_bytes {
        return Err(ModelError::Msg(format!(
            "host CE fp8: 紧凑载荷 {total}B > 原载荷 {n_bytes}B(布局异常)"
        )));
    }
    Ok(total)
}

// ============================================================================
// §0 性能钩子(perf-framework.md §四)
// ============================================================================
//
// 解释器是全部节点的唯一执行口 ⇒ 「每个算子的宿主耗时 + 调用树」一处声明、
// 全图生效。钩子≈只读:不改变计算、不新增 launch/alloc。
//
// 两道门:①编译期(debug 或 feature `perf`;不带 = 空语句零成本)
//         ②运行期 level(eval 入口读一次存入 [`PerfCtx`],热路径零全局查询)
//
// tag 律:`interp.host.<面>.<phase>.<class>`,class = 核名(登记表有界集)
// 或内建类;phase 由 [`crate::env::EvalPhase`] 定相。

/// 热路径性能面(值语义;入口一次性组装)
#[derive(Clone, Copy)]
struct PerfCtx {
    /// 运行期分级(见 `metrics::level`)
    level: u8,
    /// 阶段 tag 段(`unk`/`prefill`/`decode`/`spec`/`load`)
    phase: &'static str,
}

impl Default for PerfCtx {
    fn default() -> Self {
        Self {
            level: owl_shared::metrics::level::OFF,
            phase: "unk",
        }
    }
}

impl PerfCtx {
    fn of(env: &crate::env::EnvProvider) -> Self {
        // 非 perf 构建:`PERF_BUILD = false` 常量折叠 → 本函数空转
        if !owl_shared::metrics::PERF_BUILD {
            return Self::default();
        }
        Self {
            level: owl_shared::metrics::level(),
            phase: env.phase.tag(),
        }
    }

    /// HOST 级以上(计时准入;非 perf 构建 = 常量假)
    #[inline]
    fn host(self) -> bool {
        owl_shared::metrics::PERF_BUILD && self.level >= owl_shared::metrics::level::HOST
    }
}

/// 样本落账(直用 API:不经宏,故 release 亦有效)
#[inline]
fn perf_rec(tag: &str, dur: std::time::Duration) {
    owl_shared::metrics::with_metrics_store(|s| s.timer_record_tag(tag, dur, file!(), line!()));
}

/// 计数落账
#[inline]
fn perf_cnt(tag: &str, n: u64) {
    owl_shared::metrics::with_metrics_store(|s| s.counter_add(tag, n, file!(), line!()));
}

// 块池预算 / 回收开关的**唯一来源** = `EnvProvider.interp`(2026-10-21
// 配置收编:原 `OWL_BLOCK_POOL` / `OWL_NO_RECLAIM` env 已退场)。
//
// 两个旋钮都在**入口一次性定谳**(内部 `InterpEnv` / `[store] no_reclaim`)
// —— 解释器不再有任何 env 读取,热路径零查询。

/// 分段秒表(`Call` 臂宿主链分段:resolve/build/alloc/lower/launch)
struct LapTimer {
    at: std::time::Instant,
}

impl LapTimer {
    #[inline]
    fn start() -> Self {
        Self {
            at: std::time::Instant::now(),
        }
    }
    /// 落上一段账并重置
    #[inline]
    fn lap(&mut self, tag: &str) {
        let now = std::time::Instant::now();
        perf_rec(tag, now.saturating_duration_since(self.at));
        self.at = now;
    }
}

/// 算子类名(有界词表;`Call` 臂在 resolve 后用核名覆写)
fn builtin_class(op: &Op) -> &'static str {
    match op {
        Op::Htod { .. } => "htod",
        Op::Zeros => "zeros",
        Op::Block { .. } => "block",
        Op::Reshape | Op::SliceView { .. } => "view",
        Op::SlotWrite => "slot_write",
        Op::Route { .. } => "route",
        Op::Join => "join",
        Op::Matmul | Op::MatmulNt | Op::MatmulNtBias { .. } | Op::MatmulNtFp8 { .. } => "gemm",
        Op::Call { .. } => "call",
        Op::Uninit => "uninit",
        Op::CpuShareSubmit { .. } => "cpu_share_submit",
        Op::CpuShareFinish { .. } => "cpu_share_finish",
        Op::CallDst { .. } => "call_dst",
        #[allow(unreachable_patterns)]
        _ => "other",
    }
}

// ============================================================================
// §1 异步解释器:eval(层入口)/ eval_ops(树归约;引擎主路径)
// ============================================================================

/// **htod 场地登记表**（进程级，防复发护栏；2026-12-17）。
///
/// 为什么必须有它：场地的偏移表 `ctx.htod_off` 是**每次 eval 新建的**，而场地块
/// 是**跨 eval 共享的**。若某节点在 A 次 eval 入场地、却在 B 次 eval 被消费，
/// B 的侧表里没有它 ⇒ 实参退化成 `Arg::Block`(offset 0) ⇒ 核读到场地头部
/// （**2026-12-16 的 NaN 案就是这条**：rope 把 slots 当 cos/sin）。
///
/// 这张表把"入过场地"这件事记成**进程级事实**：消费面查不到本次 eval 的偏移时，
/// 若这里能查到 ⇒ **响亮毒化**（不再静默读 offset 0）。
/// 有界：只在入场地时插入；`cap` 见下（超过即清空，护栏退化为"少抓一次"）。
static HTOD_SLAB_REG: std::sync::OnceLock<std::sync::Mutex<std::collections::HashMap<u64, (u64, usize)>>> =
    std::sync::OnceLock::new();

fn slab_reg() -> &'static std::sync::Mutex<std::collections::HashMap<u64, (u64, usize)>> {
    HTOD_SLAB_REG.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()))
}

/// 登记一次场地落位（块 id + 字节偏移）；超过上限就整表清空（护栏有界）。
fn slab_reg_insert(node: u64, block: u64, off: usize) {
    if let Ok(mut g) = slab_reg().lock() {
        if g.len() >= 8192 {
            g.clear();
        }
        g.insert(node, (block, off));
    }
}

/// 查某节点在**别处**入场地时的偏移（同块才算）。
fn slab_reg_lookup(node: u64, block: u64) -> Option<usize> {
    slab_reg()
        .lock()
        .ok()
        .and_then(|g| g.get(&node).copied())
        .filter(|(b, _)| *b == block)
        .map(|(_, off)| off)
}

/// **诊断用"当前 eval 是谁"标签**（`OWL_NAN_OP` 行里打印）。
///
/// 为什么要它：同一个 kernel 在 chunk 主路 / MTP catch-up / 各种 extend 里都会发，
/// 光看形状分辨不出是谁（本轮踩过：305 行 rope 是三处之一）。
static NAN_SCOPE: std::sync::Mutex<&'static str> = std::sync::Mutex::new("(none)");

/// 设置当前 eval 的标签（诊断面；生产不调用 ⇒ 恒 `(none)`）。
pub fn set_nan_scope(tag: &'static str) {
    if let Ok(mut g) = NAN_SCOPE.lock() {
        *g = tag;
    }
}

fn nan_scope() -> &'static str {
    NAN_SCOPE.lock().map(|g| *g).unwrap_or("(none)")
}

/// **诊断门**（`OWL_NAN_OP=<核名子串>`）：见 `run_op` 里的单步 NaN 扫描。
fn nan_op_hit(class: &str) -> bool {
    static PAT: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    static T0: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    static AFTER: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let pat = PAT.get_or_init(|| owl_shared::env_reader::str("OWL_NAN_OP"));
    let Some(p) = pat.as_deref().filter(|p| !p.is_empty()) else {
        return false;
    };
    // **捕获期必须静默**：boot 会为 verify/propose/decode 捕图，同步/搬运会
    // 破坏图捕获（实测 boot 直接失败）。`OWL_NAN_OP_AFTER_SECS`（缺省 100）=
    // 进程启动后多少秒才武装 —— 到时 boot（含捕图）已结束。
    if !(p == "*" || p == "all" || class.contains(p)) {
        return false;
    }
    // **武装信号优先用文件**（`OWL_NAN_OP_ARM_FILE`）：boot 期捕图必须静默，
    // 而"启动后 N 秒"这种相对时刻不可靠（首调用时刻不定）。请求前 `touch`
    // 该文件即精确武装，删掉即撤防。
    static ARM: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    if let Some(path) = ARM.get_or_init(|| owl_shared::env_reader::str("OWL_NAN_OP_ARM_FILE")) {
        return std::path::Path::new(path).exists();
    }
    let after = *AFTER.get_or_init(|| {
        owl_shared::env_reader::str("OWL_NAN_OP_AFTER_SECS")
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(u64::MAX)
    });
    let t0 = *T0.get_or_init(std::time::Instant::now);
    t0.elapsed().as_secs() >= after
}

/// 父块的 `(Bytes, dtype, n_elems)` 轻量视图（扫描用；与 `vals` 同序）。
fn parent_blocks_pre(vals: &[Bytes], t: &crate::tensor::TensorOps) -> Vec<(Bytes, Dtype, usize)> {
    vals.iter()
        .zip(t.parents.iter())
        .map(|(b, p)| (b.clone(), p.dtype, p.shape.iter().product::<usize>()))
        .collect()
}

/// 父节点的 **op 类别短名**（`htod`/`slice`/`block`/`call:名字`/…）—— 用来
/// 分辨「同一个 305 元素的位置表」到底是哪一条路建的（`ci.pos_t` = slice_view，
/// `vlm_pos` = htod；两者形状相同、值可能完全不同）。
/// 叶子 id → 场地字节偏移（`Op::Htod` 进场地时记在 `ctx.htod_off`）。
fn leaf_off(ctx: &EvalCtx<'_, impl crate::contract::DeviceClient>, leaf: u64) -> usize {
    ctx.htod_off.get(&leaf).copied().unwrap_or(0)
}

/// 沿单父链走到叶子（`reshape`/`slice`/`cast` 这类视图节点），返回叶 id ——
/// `reshape[1,t]` 的位置表到底来自 `vlm_pos`(htod) 还是 `ci.pos_t`(slice)。
fn leaf_id(p: &crate::tensor::TensorOps) -> u64 {
    let mut cur = p;
    for _ in 0..8 {
        if cur.parents.len() != 1 {
            break;
        }
        cur = &cur.parents[0];
    }
    cur.id
}

fn parent_op_kind(p: &crate::tensor::TensorOps) -> String {
    match &p.op {
        crate::ops::Op::Htod { .. } => "htod".into(),
        crate::ops::Op::SliceView { .. } => "slice".into(),
        crate::ops::Op::Block { .. } => "block".into(),
        crate::ops::Op::Call { .. } => "call".into(),
        crate::ops::Op::Reshape => "reshape".into(),
        other => format!("{other:?}")
            .split(|c: char| !c.is_alphanumeric())
            .next()
            .unwrap_or("?")
            .to_string(),
    }
}

/// 单步扫描：排水 → 读回输出 + 各父块 → 报「非有限计数 / 首个坏元素下标 / 列号」。
///
/// 列号 = `first_idx % width`（`width` = 声明形状最后一维）—— NaN 落在哪个
/// 列带上（= marlin 的哪个 n-tile）一眼可见。
async fn nan_op_scan<D: crate::contract::DeviceClient>(
    ctx: &mut EvalCtx<'_, D>,
    class: &str,
    out: &Bytes,
    dtype: Dtype,
    n_elems: usize,
    shape: &[usize],
    parents: &[(Bytes, Dtype, usize)],
    parent_kinds: &[String],
    parent_shapes: &[Vec<usize>],
    parent_ids: &[u64],
    parent_leaves: &[u64],
    args: &[owl_iface::contract::Arg],
) -> Result<(), ModelError> {
    use std::sync::atomic::{AtomicU64, Ordering};
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let seq = SEQ.fetch_add(1, Ordering::Relaxed);
    // `OWL_NAN_OP=*` ⇒ **只点名不扫描**（枚举核名/几何；前 400 条足够）
    if owl_shared::env_reader::str("OWL_NAN_OP").as_deref() == Some("*") {
        if seq < 400 {
            eprintln!("[nan-op-name] #{seq} {class} n={n_elems} shape={shape:?}");
        }
        return Ok(());
    }
    let width = shape.last().copied().unwrap_or(1).max(1);
    let rows = if width == 0 { 0 } else { n_elems / width };
    ctx.flush_batch().await?;
    let (nan, inf, first, olo, ohi) = scan_block(ctx, out, dtype, n_elems).await?;
    let mut parts = String::new();
    for (i, (b, dt, n)) in parents.iter().enumerate() {
        // 只扫**浮点**父块且 ≤ 8M 元素：int4/int8 权重 bank（几十~几百 MB）
        // 既无 NaN 语义，也不该在这里被整块 dtoh。
        if !matches!(dt, Dtype::F16 | Dtype::BF16 | Dtype::F32) || *n > 8 << 20 {
            continue;
        }
        let p_leaf = parent_leaves.get(i).copied().unwrap_or(0);
        let p_off = leaf_off(ctx, p_leaf);
        let (pn, pi, pf, plo, phi) = scan_block_at(ctx, b, *dt, *n, p_off).await?;
        if pn + pi > 0 || nan + inf > 0 {
            // 输出有非有限 ⇒ **全父块带值域**（判「输入本身就大」 vs 「核算爆」）
            parts.push_str(&format!(
                " p{i}:{}{:?}#{}→{}={n}[{plo:.3e},{phi:.3e}]{pn}nan{pi}inf first={pf:?}",
                parent_kinds.get(i).map(String::as_str).unwrap_or("?"),
                parent_shapes.get(i).cloned().unwrap_or_default(),
                parent_ids.get(i).copied().unwrap_or(0),
                parent_leaves.get(i).copied().unwrap_or(0),
            ));
        }
    }
    // **实参块**（cos/sin 表这类"常量表只作 Arg::Block(Slice) 不入图"）：
    // 不扫它们就会把「表里有 Inf」误判成「核自己算坏」（2026-12-16 本案关键）。
    let mut aout = String::new();
    for (ai, a) in args.iter().enumerate().take(24) {
        let (id, off, elems, dt) = match a {
            owl_iface::contract::Arg::Block { id, dtype, .. } => (*id, 0u64, 0u64, *dtype),
            owl_iface::contract::Arg::BlockSlice {
                id,
                byte_offset,
                elems,
                dtype,
                ..
            } => (*id, *byte_offset, *elems, *dtype),
            _ => continue,
        };
        if !matches!(dt, Dtype::F16 | Dtype::BF16 | Dtype::F32) {
            continue;
        }
        let n = if elems > 0 { elems as usize } else { 0 };
        if n == 0 || n > (8 << 20) {
            continue;
        }
        let esz = dt.size_bytes().max(1);
        let mut buf = vec![0u8; n * esz];
        ctx.flush_batch().await?;
        let b = Bytes::new(id, n, dt, 3);
        let r = if off > 0 {
            ctx.face.dtoh_at(&b, off as usize, &mut buf).await
        } else {
            ctx.face.dtoh(&b, &mut buf).await
        };
        if r.is_err() {
            continue;
        }
        let (mut an, mut ni, mut af) = (0usize, 0usize, None);
        let (mut alo, mut ahi) = (f32::INFINITY, f32::NEG_INFINITY);
        for (k, c) in buf.chunks_exact(esz).enumerate() {
            let (is_nan, is_inf) = fmt_nonfinite(c, dt);
            if let Some(v) = fmt_value(c, dt) {
                if v.is_finite() {
                    alo = alo.min(v);
                    ahi = ahi.max(v);
                }
            }
            if is_nan || is_inf {
                if af.is_none() {
                    af = Some(k);
                }
                if is_nan {
                    an += 1;
                } else {
                    ni += 1;
                }
            }
        }
        if an + ni > 0 || nan + inf > 0 {
            aout.push_str(&format!(
                " a{ai}:id{id}+arg_off={off}/reg_off={}={n}[{alo:.3e},{ahi:.3e}]{an}nan+{ni}inf first={af:?}",
                leaf_off(ctx, id)
            ));
        }
    }
    eprintln!(
        "[nan-op] #{seq} [{}] {class} rows={rows} w={width} n={n_elems} out=[{olo:.3e},{ohi:.3e}]{nan}nan+{inf}inf first={first:?} (col={:?}) in={parts:?}{aout}",
        nan_scope(),
        first.map(|i| i % width)
    );
    Ok(())
}

/// 单元素取值（f16/bf16/f32；其它 dtype 返回 None）。
fn fmt_value(c: &[u8], dt: Dtype) -> Option<f32> {
    match dt {
        Dtype::F16 => Some(half::f16::from_le_bytes([c[0], c[1]]).to_f32()),
        Dtype::BF16 => Some(half::bf16::from_le_bytes([c[0], c[1]]).to_f32()),
        Dtype::F32 => Some(f32::from_le_bytes([c[0], c[1], c[2], c[3]])),
        _ => None,
    }
}

/// 单元素非有限分类（f16/bf16/f32）。
fn fmt_nonfinite(c: &[u8], dt: Dtype) -> (bool, bool) {
    match dt {
        Dtype::F16 => {
            let v = half::f16::from_le_bytes([c[0], c[1]]).to_f32();
            (v.is_nan(), v.is_infinite())
        }
        Dtype::BF16 => {
            let v = half::bf16::from_le_bytes([c[0], c[1]]).to_f32();
            (v.is_nan(), v.is_infinite())
        }
        Dtype::F32 => {
            let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            (v.is_nan(), v.is_infinite())
        }
        _ => (false, false),
    }
}

/// 带**块内字节偏移**的读回（场地档 Htod 的视图：`Bytes` 只带块 id，偏移在
/// `ctx.htod_off`/`Arg::BlockSlice` 里 ⇒ 不带偏移会读到场地头部，误判内容）。
async fn scan_block_at<D: crate::contract::DeviceClient>(
    ctx: &mut EvalCtx<'_, D>,
    b: &Bytes,
    dt: Dtype,
    n: usize,
    off: usize,
) -> Result<(usize, usize, Option<usize>, f32, f32), ModelError> {
    if off == 0 {
        return scan_block(ctx, b, dt, n).await;
    }
    let esz = dt.size_bytes().max(1);
    let mut buf = vec![0u8; n * esz];
    ctx.flush_batch().await?;
    ctx.face.dtoh_at(b, off, &mut buf).await?;
    Ok(count_nonfinite(&buf, dt))
}

/// 读回一块并数非有限，返回 `(nan, inf, 首个非有限元素下标)`。
async fn scan_block<D: crate::contract::DeviceClient>(
    ctx: &mut EvalCtx<'_, D>,
    b: &Bytes,
    dt: Dtype,
    n: usize,
) -> Result<(usize, usize, Option<usize>, f32, f32), ModelError> {
    let n = n.min(b.len.max(n));
    let esz = dt.size_bytes().max(1);
    if n == 0 {
        return Ok((0, 0, None, 0.0, 0.0));
    }
    let mut buf = vec![0u8; n * esz];
    ctx.flush_batch().await?;
    ctx.face.dtoh(b, &mut buf).await?;
    let (mut nan, mut inf) = (0usize, 0usize);
    let mut first = None;
    let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
    for (i, c) in buf.chunks_exact(esz).enumerate() {
        let (is_nan, is_inf, v) = match dt {
            Dtype::F16 => {
                let v = half::f16::from_le_bytes([c[0], c[1]]).to_f32();
                (v.is_nan(), v.is_infinite(), v)
            }
            Dtype::BF16 => {
                let v = half::bf16::from_le_bytes([c[0], c[1]]).to_f32();
                (v.is_nan(), v.is_infinite(), v)
            }
            Dtype::F32 => {
                let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                (v.is_nan(), v.is_infinite(), v)
            }
            // 非浮点块（权重/I8/表）不猜：只报 0（它们本来也没有 NaN 语义）
            _ => (false, false, 0.0),
        };
        if v.is_finite() {
            lo = lo.min(v);
            hi = hi.max(v);
        }
        if is_nan || is_inf {
            if first.is_none() {
                first = Some(i);
            }
            if is_nan {
                nan += 1;
            } else {
                inf += 1;
            }
        }
    }
    if nan + inf == n {
        lo = 0.0;
        hi = 0.0;
    }
    Ok((nan, inf, first, lo, hi))
}

/// 纯计数（buf 版；`scan_block`/`scan_block_at` 共用）。
fn count_nonfinite(buf: &[u8], dt: Dtype) -> (usize, usize, Option<usize>, f32, f32) {
    let esz = dt.size_bytes().max(1);
    let n = buf.len() / esz;
    let (mut nan, mut inf, mut first) = (0usize, 0usize, None);
    let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
    for (i, c) in buf.chunks_exact(esz).enumerate() {
        let (is_nan, is_inf) = fmt_nonfinite(c, dt);
        if let Some(v) = fmt_value(c, dt) {
            if v.is_finite() {
                lo = lo.min(v);
                hi = hi.max(v);
            }
        }
        if is_nan || is_inf {
            if first.is_none() {
                first = Some(i);
            }
            if is_nan {
                nan += 1;
            } else {
                inf += 1;
            }
        }
    }
    if nan + inf == n {
        lo = 0.0;
        hi = 0.0;
    }
    (nan, inf, first, lo, hi)
}

/// **诊断门**（`OWL_ZERO_ALLOC=1`）：见 [`Interp::alloc_out`] 的注。
/// 每次读 env 太贵 ⇒ 进程内缓存一次（诊断面，不改生产行为）。
fn zero_alloc_probe() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        owl_shared::env_reader::str("OWL_ZERO_ALLOC")
            .is_some_and(|v| v != "0" && !v.is_empty())
    })
}

/// 计算执行(层级入口):驱动层的 `Module::forward` 声明并归约。
/// 解释器自己调用层钩子并为它传递 ctx —— 使用者只给层与输入。
///
/// ```rust,ignore
/// let out = eval(&mlp, &xs, face, &ForwardCtx::minimal(1)).await?;
/// ```
pub async fn eval<M, D>(
    layer: &M,
    xs: &TensorOps,
    face: &mut D,
    ctx: &crate::module::ForwardCtx<'_>,
) -> Result<Bytes, ModelError>
where
    M: crate::module::Module,
    D: crate::contract::DeviceClient,
{
    let ops = layer.forward(xs, ctx); // 层产出声明(ctx 引用透传)
    eval_ops(ops.step(), face).await // 解释器归约
}

/// 声明树求值(内部件;供手工子树/非层根的归约):自叶向根,
/// 逐节点翻译为原语调用(face = 后端句柄)。
/// 块字节 → host f32(按块 dtype;f16 基线后观测面统一走此解码。
/// 字节口径纪律:读回长度一律 `elem 数 × dtype.size_bytes()`,禁硬编码)
pub(crate) fn decode_host(dtype: Dtype, buf: &[u8]) -> Vec<f32> {
    match dtype {
        Dtype::F16 => buf
            .chunks_exact(2)
            .map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32())
            .collect(),
        Dtype::BF16 => buf
            .chunks_exact(2)
            .map(|c| half::bf16::from_le_bytes([c[0], c[1]]).to_f32())
            .collect(),
        Dtype::F32 => buf
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
        // U32(frontier 等 id 块):位型直释(观测统计只对浮点块有意义)
        Dtype::U32 => buf
            .chunks_exact(4)
            .map(|c| f32::from_bits(u32::from_le_bytes([c[0], c[1], c[2], c[3]])))
            .collect(),
        // U8(不透明字节)/ F8 两种(字节口径)/ **I8(按有符号解!)** —— 观测面
        // 只用于统计量级(池内容不是激活);`I8` 若按无符号读会系统性偏 +128
        Dtype::U8 | Dtype::F8E4M3 | Dtype::F8E5M2 => buf.iter().map(|b| *b as f32).collect(),
        Dtype::I8 => buf.iter().map(|b| (*b as i8) as f32).collect(),
    }
}

pub fn eval_ops<'a, D>(
    t: &'a TensorOps,
    face: &'a mut D,
) -> Pin<Box<dyn Future<Output = Result<Bytes, ModelError>> + Send + 'a>>
where
    D: crate::contract::DeviceClient + 'a,
{
    eval_ops_env(t, face, crate::env::EnvProvider::default(), None)
}

/// 带环境的求值(EnvProvider;engine 供给,Call 臂按 hw/page/trace 执行)。
/// `tp` = 张量并行上下文(**S4 ⑤ 注入口**;`None` = 单卡,零分支代价)。
pub fn eval_ops_env<'a, D>(
    t: &'a TensorOps,
    face: &'a mut D,
    env: crate::env::EnvProvider,
    tp: Option<&'a crate::module::TpCtx>,
) -> Pin<Box<dyn Future<Output = Result<Bytes, ModelError>> + Send + 'a>>
where
    D: crate::contract::DeviceClient + 'a,
{
    Box::pin(async move {
        let perf = PerfCtx::of(&env);
        let mut ctx = EvalCtx {
            face,
            memo: std::collections::HashMap::new(),
            tap: None,
            arena: Vec::new(),
            arena_set: std::collections::HashSet::new(),
            block_users: std::collections::HashMap::new(),
            pending: std::collections::HashMap::new(),
            reclaim: false,
            perf,
            env,
            pool: None,
            tp: tp.cloned(),
            cpu_pending: std::collections::HashMap::new(),
            htod_slab: None,
            htod_cursor: 0,
            htod_off: std::collections::HashMap::new(),
            slab_leak: None,
            htod_watermark: crate::tensor::next_node_id(),
            htod_n_slab: 0,
            htod_n_old: 0,
        };
        let root = match _eval_rec(t, &mut ctx).await {
            Ok(r) => r,
            Err(e) => {
                // 错误路径也要把队列排空(否则句柄被"还有 N 条未提交"毒住,
                // 后续 turn 的每条命令都被拒)
                let _ = ctx.flush_batch().await;
                return Err(e);
            }
        };
        ctx.flush_batch().await?;
        // 非 scoped 口径:竞技场原样丢弃(块常驻,历史行为不变)
        Ok(root)
    })
}

/// 带竞技场的求值(E2a,2026-09-27):返回 (根块, 中间块候选表)。
/// 竞技场 = 本次求值新建的全部块 id(Htod/Alloc/launch 输出;CSE 去重);
/// 候选表 = 竞技场 - 根。调用方在收割根数据后 `face.free(&candidates)`
/// 归还设备池 —— 不再引用即焚,消除 eval 中间块零回收的线性累积
/// (4k 双 turn ~24GB OOM 立案见 roadmap E2)。安全前提:free 前根
/// 已 dtoh(COMPUTE 排空);图捕获期禁用(捕获块 = slab 切片)。
///
/// **活性中途回收(2026-10-02;scoped 独占)**:整 chunk SSA 图宽问题
/// —— 27B prefill chunk 的全 64 层中间块同时存活(峰值 ~4GB),chunk
/// 被内存封顶在 128,发射摊薄锁死(prefill 差 vLLM 1.76× 主根因)。本
/// 口径在预过波里给每节点记剩余消费者数(+1 = 调用方持根),每个节点
/// 执行完后递减各父节点;计零 = 节点死亡 → 块归属减一,归零且竞技场
/// 原生 → 立即 `face.free`(流序 free:消费 kernel 已入队,同流保序。
/// 透传臂 Reshape/SlotWrite 与父共享块 → 块归属按块计数,不按节点。
/// scoped 结束时候选表 = 仍存活者(通常仅根外的零星),逐层收割后
/// 图宽 = 峰值活跃集,chunk 可提至 ≥1024。)
#[allow(clippy::type_complexity)] // 手写 boxed async fn 返回型
pub fn eval_ops_scoped<'a, D>(
    t: &'a TensorOps,
    face: &'a mut D,
) -> Pin<Box<dyn Future<Output = Result<(Bytes, Vec<u64>), ModelError>> + Send + 'a>>
where
    D: crate::contract::DeviceClient + 'a,
{
    eval_ops_scoped_env(t, face, crate::env::EnvProvider::default(), None)
}

/// 带环境的 scoped 求值(EnvProvider;engine 供给;`tp` 注入口同 [`eval_ops_env`])
#[allow(clippy::type_complexity)] // 手写 boxed async fn 返回型
pub fn eval_ops_scoped_env<'a, D>(
    t: &'a TensorOps,
    face: &'a mut D,
    env: crate::env::EnvProvider,
    tp: Option<&'a crate::module::TpCtx>,
) -> Pin<Box<dyn Future<Output = Result<(Bytes, Vec<u64>), ModelError>> + Send + 'a>>
where
    D: crate::contract::DeviceClient + 'a,
{
    eval_ops_scoped_env_pool(t, face, env, tp, env.interp.block_pool_bytes, None, None)
}

/// **带小表 Htod 场地的 scoped 口径**（PP 段间流水，2026-12-16）。
///
/// 与 [`eval_ops_scoped_env`] 同语义，只是把 `Op::Htod` 改成"进持久场地 +
/// 记账式写"。`slab = None` ⇒ 与旧口逐位同。
#[allow(clippy::type_complexity)] // 手写 boxed async fn 返回型
pub fn eval_ops_scoped_env_slab<'a, D>(
    t: &'a TensorOps,
    face: &'a mut D,
    env: crate::env::EnvProvider,
    tp: Option<&'a crate::module::TpCtx>,
    slab: Option<HtodSlab>,
) -> Pin<Box<dyn Future<Output = Result<(Bytes, Vec<u64>), ModelError>> + Send + 'a>>
where
    D: crate::contract::DeviceClient + 'a,
{
    eval_ops_scoped_env_pool(t, face, env, tp, env.interp.block_pool_bytes, slab, None)
}

/// **＋跨 eval 持久块池**（2026-12-16；见 [`PoolRef`]）。
#[allow(clippy::type_complexity, clippy::too_many_arguments)] // 手写 boxed async fn 返回型
pub fn eval_ops_scoped_env_slab_pool<'a, D>(
    t: &'a TensorOps,
    face: &'a mut D,
    env: crate::env::EnvProvider,
    tp: Option<&'a crate::module::TpCtx>,
    slab: Option<HtodSlab>,
    pool: Option<&'a mut BlockPool>,
) -> Pin<Box<dyn Future<Output = Result<(Bytes, Vec<u64>), ModelError>> + Send + 'a>>
where
    D: crate::contract::DeviceClient + 'a,
{
    eval_ops_scoped_env_pool(t, face, env, tp, env.interp.block_pool_bytes, slab, pool)
}

/// scoped 求值 + **显式块池预算**(0 = 关;P1″)。
/// 测试面直传预算 ⇒ 不依赖进程级 env;生产入口走 [`block_pool_budget`]。
#[allow(clippy::type_complexity)] // 手写 boxed async fn 返回型
pub(crate) fn eval_ops_scoped_env_pool<'a, D>(
    t: &'a TensorOps,
    face: &'a mut D,
    env: crate::env::EnvProvider,
    tp: Option<&'a crate::module::TpCtx>,
    pool_budget: usize,
    slab: Option<HtodSlab>,
    pool: Option<&'a mut BlockPool>,
) -> Pin<Box<dyn Future<Output = Result<(Bytes, Vec<u64>), ModelError>> + Send + 'a>>
where
    D: crate::contract::DeviceClient + 'a,
{
    Box::pin(async move {
        let perf = PerfCtx::of(&env);
        let mut ctx = EvalCtx {
            face,
            memo: std::collections::HashMap::new(),
            tap: None,
            arena: Vec::new(),
            arena_set: std::collections::HashSet::new(),
            block_users: std::collections::HashMap::new(),
            pending: count_pending(t),
            reclaim: !env.interp.no_reclaim,
            perf,
            env,
            pool: pool
                .map(PoolRef::Borrowed)
                .or_else(|| (pool_budget > 0).then(|| PoolRef::Owned(BlockPool::new(pool_budget)))),
            tp: tp.cloned(),
            cpu_pending: std::collections::HashMap::new(),
            htod_slab: slab,
            htod_cursor: 0,
            htod_off: std::collections::HashMap::new(),
            slab_leak: None,
            htod_watermark: crate::tensor::next_node_id(),
            htod_n_slab: 0,
            htod_n_old: 0,
        };
        let r = _eval_rec(t, &mut ctx).await;
        // 池**无论成败都要抽干**:错误路径不抽 = 缓存块被遗弃而 server 仍认
        // 它们 owned(真漏显存)。主路错优先(池错只降级不掩盖)。
        let flushed = ctx.flush_pool().await;
        let r = match (r, flushed) {
            (Ok(root), Ok(())) => Ok(root),
            (Ok(_), Err(e)) => Err(e),
            (Err(e), _) => Err(e),
        };
        // **失败不留尸**（C 线 8034ac0a 移植；与 `eval_ops_multi_env` 同口径）：
        // 早期 return 会让本次求值在竞技场里新分配的块**整套泄漏** —— 根没人接手、
        // 调用方也拿不到候选表。真机现场：被 `store` 资源耗尽拒掉的 turn 每次漏
        // 4~8 块（`owl_hc_norm_concat_f16` 单块 16 MiB、`ple.emb` 4 MiB …），池被
        // 漏光后**永不恢复**（后续请求全部 0 输出，15 点矩阵后 10 点全废）。
        // 归还是 best-effort：主错误优先，归还失败只记 warn（不掩盖原错）。
        if let Err(e) = r {
            let mut cand: Vec<u64> = std::mem::take(&mut ctx.arena);
            cand.retain(|id| ctx.arena_set.contains(id));
            cand.sort_unstable();
            cand.dedup();
            if !cand.is_empty() {
                if let Err(fe) = ctx.face.free(&cand).await {
                    owl_shared::log_warn!(
                        "eval",
                        "失败清理:归还竞技场 {} 块失败（不掩盖原错）：{fe}",
                        cand.len()
                    );
                }
            }
            return Err(e);
        }
        // 判据：`Err` 已在上面提前返回 ⇒ 此处必为 `Ok`（结构上不可失败）。
        let root = r.expect("scoped eval: 错误分支已 return");
        let mut candidates = std::mem::take(&mut ctx.arena);
        // **候选表去重**(2026-10-20):块 id 会被**池复用**(同一 eval 内先还后取)
        // ⇒ 同一个 id 可能在 `arena` 里出现两次(前一条命 + 后一条命)。
        // 契约是"归还清单里每块一次",重复发 = 双 free(现已被 `DeviceHandle`
        // 硬拒并报错)。这里在出口处钉死。
        candidates.retain(|id| *id != root.id && ctx.arena_set.contains(id));
        candidates.sort_unstable();
        candidates.dedup();
        Ok((root, candidates))
    })
}

/// 多根共享 memo 求值(刀1.6,2026-10-03):**捕获窗单次执行多输出树**
/// —— 修复「每输出一棵独立整模重执行」的图内重复(捕获图含 2.64×
/// 整模内核,回放税翻倍的历史包袱一次性清除)。roots 各自归约,共享
/// CSE 备忘录(同 id 单次求值);语义与逐根 eval_ops 完全一致,
/// 仅消除跨根重复执行。竞技场/回收 = plain 口径(块常驻,图捕获用)。
pub fn eval_ops_multi<'a, D>(
    roots: &'a [&'a TensorOps],
    face: &'a mut D,
    tp: Option<&'a crate::module::TpCtx>,
) -> Pin<Box<dyn Future<Output = Result<Vec<Bytes>, ModelError>> + Send + 'a>>
where
    D: crate::contract::DeviceClient + 'a,
{
    eval_ops_multi_env(roots, face, crate::env::EnvProvider::default(), tp)
}

/// 多根 + 环境(E5-DF2;prefill taps 同树多根,层声明 env 与执行 env 双通;
/// `tp` 注入口同 [`eval_ops_env`])
pub fn eval_ops_multi_env<'a, D>(
    roots: &'a [&'a TensorOps],
    face: &'a mut D,
    env: crate::env::EnvProvider,
    tp: Option<&'a crate::module::TpCtx>,
) -> Pin<Box<dyn Future<Output = Result<Vec<Bytes>, ModelError>> + Send + 'a>>
where
    D: crate::contract::DeviceClient + 'a,
{
    Box::pin(async move {
        let perf = PerfCtx::of(&env);
        let mut ctx = EvalCtx {
            face,
            memo: std::collections::HashMap::new(),
            tap: None,
            arena: Vec::new(),
            arena_set: std::collections::HashSet::new(),
            block_users: std::collections::HashMap::new(),
            pending: std::collections::HashMap::new(),
            reclaim: false,
            perf,
            env,
            pool: None,
            tp: tp.cloned(),
            cpu_pending: std::collections::HashMap::new(),
            htod_slab: None,
            htod_cursor: 0,
            htod_off: std::collections::HashMap::new(),
            slab_leak: None,
            htod_watermark: crate::tensor::next_node_id(),
            htod_n_slab: 0,
            htod_n_old: 0,
        };
        let mut out = Vec::with_capacity(roots.len());
        for r in roots {
            match _eval_rec(r, &mut ctx).await {
                Ok(b) => out.push(b),
                Err(e) => {
                    let _ = ctx.flush_batch().await;
                    return Err(e);
                }
            }
        }
        ctx.flush_batch().await?;
        Ok(out)
    })
}

/// 多根 + 竞技场回收(B6.3 后泄漏案,2026-10-10):roots 各自归约共享
/// CSE;pending = 各根 count_pending 合并(共享子树用户数累加);求值
/// 完成后 candidates = arena − 根集就地 face.free(流序 free:消费
/// kernel 已入队,同流保序 —— 与 scoped 单根同一法律)。
/// 用途:运行期副作用树(K0 写哑根/encode 等)——roots 仅触发执行,
/// 中间块不再被引用;捕获窗仍必须用 plain eval_ops_multi_env(块常驻)。
pub fn eval_ops_multi_scoped_env<'a, D>(
    roots: &'a [&'a TensorOps],
    face: &'a mut D,
    env: crate::env::EnvProvider,
    tp: Option<&'a crate::module::TpCtx>,
) -> Pin<Box<dyn Future<Output = Result<Vec<Bytes>, ModelError>> + Send + 'a>>
where
    D: crate::contract::DeviceClient + 'a,
{
    eval_multi_scoped_inner(roots, face, env, tp, true, None, None, None)
}

/// **带小表 Htod 场地的多根 scoped 口径**（PP 段间流水，2026-12-16）。
///
/// 与 [`eval_ops_multi_scoped_env`] 完全同语义，只是把 `Op::Htod` 的小表写
/// 改成"进持久场地 + 记账式写"（见 [`HtodSlab`]）—— 一个 chunk 内二十多个
/// Htod 不再每拍把设备排空一次。`slab = None` 与旧口逐位同（老路径）。
pub fn eval_ops_multi_scoped_env_slab<'a, D>(
    roots: &'a [&'a TensorOps],
    face: &'a mut D,
    env: crate::env::EnvProvider,
    tp: Option<&'a crate::module::TpCtx>,
    slab: Option<HtodSlab>,
) -> Pin<Box<dyn Future<Output = Result<Vec<Bytes>, ModelError>> + Send + 'a>>
where
    D: crate::contract::DeviceClient + 'a,
{
    eval_multi_scoped_inner(roots, face, env, tp, true, None, slab, None)
}

/// **＋跨 eval 持久块池**（2026-12-16）：`pool = Some` ⇒ 复用引擎持有的池
/// （chunk 之间零真分配）；解释器收尾只 `recycle()`。
#[allow(clippy::too_many_arguments)]
pub fn eval_ops_multi_scoped_env_slab_pool<'a, D>(
    roots: &'a [&'a TensorOps],
    face: &'a mut D,
    env: crate::env::EnvProvider,
    tp: Option<&'a crate::module::TpCtx>,
    slab: Option<HtodSlab>,
    pool: Option<&'a mut BlockPool>,
) -> Pin<Box<dyn Future<Output = Result<Vec<Bytes>, ModelError>> + Send + 'a>>
where
    D: crate::contract::DeviceClient + 'a,
{
    eval_multi_scoped_inner(roots, face, env, tp, true, None, slab, pool)
}

/// **副作用根口径**(2026-10-19 泄漏定谳):与
/// [`eval_ops_multi_scoped_env`] 同,但**根也在收尾后归还** —— 用于"根只是
/// 契约 4 的占位、**没人读它的值**"的场景(核就地写池;如 DFlash2 `encode_kv`
/// 的哑根:核把 K/V 写进池块,末位出参只是槽序占位)。
///
/// **契约**:调用方不得在返回后再读这些块(返回的 `Bytes` 仅供诊断/计数)。
/// 为什么必须显式分两个口:哑根当"根"传是为了**触发执行**;若照 scoped 口径
/// 保留根,则每调用一次就漏一个块(实测:DFlash2 5 层 encode = **+5 块/轮**
/// 永久在借,`/debug/vram` 的 `turn:N` 列逐轮爬坡的**主因**)。
pub fn eval_ops_side_effect_env<'a, D>(
    roots: &'a [&'a TensorOps],
    face: &'a mut D,
    env: crate::env::EnvProvider,
    tp: Option<&'a crate::module::TpCtx>,
) -> Pin<Box<dyn Future<Output = Result<Vec<Bytes>, ModelError>> + Send + 'a>>
where
    D: crate::contract::DeviceClient + 'a,
{
    eval_multi_scoped_inner(roots, face, env, tp, false, None, None, None)
}

/// **多根 side-effect + Htod 场地 + 持久块池**（2026-12-16 M5-c 的 side-effect 对位）。
///
/// 语义 = [`eval_ops_side_effect_env`]（根只触发执行、收尾自还）+ main 的
/// `_slab_pool` 形参。MTP catch-up 的 KV-only 档两头都要：根是写核（必须 side-effect
/// 口径），同 chunk 的小表 Htod 又要走场地/持久池（否则每发 Htod 都等 chunk 排水）。
pub fn eval_ops_side_effect_env_slab_pool<'a, D>(
    roots: &'a [&'a TensorOps],
    face: &'a mut D,
    env: crate::env::EnvProvider,
    tp: Option<&'a crate::module::TpCtx>,
    slab: Option<HtodSlab>,
    pool: Option<&'a mut BlockPool>,
) -> Pin<Box<dyn Future<Output = Result<Vec<Bytes>, ModelError>> + Send + 'a>>
where
    D: crate::contract::DeviceClient + 'a,
{
    eval_multi_scoped_inner(roots, face, env, tp, false, None, slab, pool)
}

/// **多根 side-effect + 显式块池预算**(0 = 关;>0 = 发射走**累积批**)。
///
/// 与 [`eval_ops_side_effect_env`] 同口径(根只用于触发执行,收尾即还),但
/// 显式给出块池预算 ⇒ `pool_budget > 0` 时逐节点走 `queue`、作用域收尾一次
/// `flush` —— **N 个根只花一条信箱往返**。用途:池内原地算子族(如 K 重转
/// 逐层一发)在块池关闭（生产固定 0）的档位也要批量发射
/// (27B/TP2 实测:16 层 × 2 rank 逐发 ≈ 6.3 ms,其中发射占 ~95%)。
pub fn eval_ops_side_effect_env_pool<'a, D>(
    roots: &'a [&'a TensorOps],
    face: &'a mut D,
    env: crate::env::EnvProvider,
    tp: Option<&'a crate::module::TpCtx>,
    pool_budget: usize,
) -> Pin<Box<dyn Future<Output = Result<Vec<Bytes>, ModelError>> + Send + 'a>>
where
    D: crate::contract::DeviceClient + 'a,
{
    eval_multi_scoped_inner(roots, face, env, tp, false, Some(pool_budget), None, None)
}

/// 多根 scoped 的**唯一实现体**(三个公共口 = `keep_roots` 两档 + 预算覆盖)。
fn eval_multi_scoped_inner<'a, D>(
    roots: &'a [&'a TensorOps],
    face: &'a mut D,
    env: crate::env::EnvProvider,
    tp: Option<&'a crate::module::TpCtx>,
    keep_roots: bool,
    pool_budget: Option<usize>,
    htod_slab: Option<HtodSlab>,
    pool_ref: Option<&'a mut BlockPool>,
) -> Pin<Box<dyn Future<Output = Result<Vec<Bytes>, ModelError>> + Send + 'a>>
where
    D: crate::contract::DeviceClient + 'a,
{
    Box::pin(async move {
        // ⚠️ **多根边只数一次**(2026-10-19 §8.31):旧口径逐根相加,在"根套根"
        // (Q 槽 / DFlash2 taps:根节点在主根子树里)时把共享子树的边数 k 次 ⇒
        // `pending` 恒多算 ⇒ 中途活性回收整体失效(真回收 14/新块 1431 实测)。
        let pending = count_pending_multi(roots);
        let perf = PerfCtx::of(&env);
        // 预算覆盖:显式给值优先(批量发射的开关就是它 > 0),否则按档位环境
        let pool_budget = pool_budget.unwrap_or(env.interp.block_pool_bytes);
        let mut ctx = EvalCtx {
            face,
            memo: std::collections::HashMap::new(),
            tap: None,
            arena: Vec::new(),
            arena_set: std::collections::HashSet::new(),
            block_users: std::collections::HashMap::new(),
            pending,
            reclaim: true,
            perf,
            env,
            pool: pool_ref
                .map(PoolRef::Borrowed)
                .or_else(|| (pool_budget > 0).then(|| PoolRef::Owned(BlockPool::new(pool_budget)))),
            tp: tp.cloned(),
            cpu_pending: std::collections::HashMap::new(),
            htod_slab,
            htod_cursor: 0,
            htod_off: std::collections::HashMap::new(),
            slab_leak: None,
            htod_watermark: crate::tensor::next_node_id(),
            htod_n_slab: 0,
            htod_n_old: 0,
        };
        let mut out = Vec::with_capacity(roots.len());
        for r in roots {
            // **错误路径也必须抽干竞技场**(2026-10-16 实测定谳):早退(求值途中
            // 任一节点失败)会让本次求值的**全部活块整套泄漏**(下面的末尾清扫根本
            // 跑不到)。27B prefill 一次就是 GB 级 —— 桶族失败链就是这样被毒死的:
            // 第一个桶 warmup 失败 → 泄漏 ~GB → 后面每个桶(含只需 5MiB 的)都跟着失败。
            match _eval_rec(r, &mut ctx).await {
                Ok(b) => out.push(b),
                Err(e) => {
                    let _ = ctx.flush_pool().await; // flush_pool 内先提交累积批
                    let mut cand: Vec<u64> = std::mem::take(&mut ctx.arena);
                    cand.retain(|id| ctx.arena_set.contains(id));
                    cand.sort_unstable();
                    cand.dedup();
                    if !cand.is_empty() {
                        let _ = ctx.face.free(&cand).await; // 回收失败不掩盖原错
                    }
                    return Err(e);
                }
            }
        }
        ctx.flush_pool().await?;
        // **活性收尾归因**(门:`[probes] live_diag`;原 OWL_LIVE_DIAG;2026-10-19):
        // "真回收几乎为 0"时唯一要问的 = **memo 里还剩什么、靠什么吊着**:
        // 节点的 `pending`(预波消费者计数未归零)还是块的 `users`(别名/持有者)。
        // 打印前 6 大残块的 (bytes, users, pending, name) + 直方图 ⇒ 一眼定位。
        if ctx.env.diag.live_diag {
            let mut hist = [0usize; 4]; // pending==0 / ==1 / ==2 / >=3
            let mut users_hist = [0usize; 4];
            let mut live_bytes = 0usize;
            let mut rows: Vec<(usize, u64, usize, usize, String)> = Vec::new();
            for (nid, b) in ctx.memo.iter() {
                let p = ctx.pending.get(nid).copied().unwrap_or(0);
                let u = ctx.block_users.get(&b.id).copied().unwrap_or(0);
                hist[p.min(3)] += 1;
                users_hist[u.min(3)] += 1;
                let bytes = b.len.saturating_mul(b.dtype.size_bytes());
                live_bytes += bytes;
                rows.push((bytes, *nid, u, p, format!("{:?}", b.id)));
            }
            rows.sort_unstable_by_key(|r| std::cmp::Reverse(r.0));
            let top: Vec<String> = rows
                .iter()
                .take(6)
                .map(|(by, nid, u, p, bid)| {
                    format!(
                        "{:.1}MB node{nid} block{bid} u={u} p={p}",
                        *by as f64 / 1048576.0
                    )
                })
                .collect();
            owl_shared::log_debug!(
                "live-diag",
                "memo 剩 {} 节点 / {} MiB ‖ 节点 pending 直方图 [=0 {}, =1 {}, =2 {}, ≥3 {}] ‖ 块 users 直方图 [=0 {}, =1 {}, =2 {}, ≥3 {}] ‖ 最大残余: {}",
                ctx.memo.len(),
                live_bytes >> 20,
                hist[0], hist[1], hist[2], hist[3],
                users_hist[0], users_hist[1], users_hist[2], users_hist[3],
                top.join(" ｜ ")
            );
        }
        let root_ids: std::collections::HashSet<u64> = out.iter().map(|b| b.id).collect();
        let mut candidates: Vec<u64> = std::mem::take(&mut ctx.arena);
        // `keep_roots = false`(副作用根口径)⇒ 根**也在候选里**(没人会再读它们)
        candidates
            .retain(|id| ctx.arena_set.contains(id) && (!keep_roots || !root_ids.contains(id)));
        candidates.sort_unstable();
        candidates.dedup();
        if !candidates.is_empty() {
            ctx.flush_batch().await?;
            ctx.face.free(&candidates).await?;
        }
        Ok(out)
    })
}

// ============================================================================
// 段求值面 —— **已随 piecewise 退役**(2026-10-18,W5)
// ============================================================================
//
// 原址:`BreakDecl`(断点登记)/ `EvalCarry`(跨段接力棒)/ `SegMode`(段求值口径)/
// `eval_segment`(分段求值 + 钉块覆盖 + 宿主标量槽补丁)。
//
// **为什么退役**:W3/W4 之后 FI 核留在捕获图内、调度表由窗外 `fi_plan_sync` 刷
// ⇒ 断点面零消费者;而它正是"接力棒每步只增(新节点 id)⇒ 段末 `memo.retain`
// 每步 16×O(N) ⇒ 端到端 O(步数²)"那条慢化病的宿主(设计卷 §3.3)。
// 需要分段求值时从 git 历史取回(`docs/piecewise-断点图-设计与实现.md` 已标退役)。

/// 带观测的求值(interpreter-tap.md §4.2):归约语义与 [`eval_ops`]
/// 完全一致,仅在每个节点 After 窗口发事件 —— 数据读取(Stats/Bytes)
/// 由解释器代执行,tap 零执行权(观测窗口律,候选 §四 律 25)。
pub fn eval_ops_tap<'a, D>(
    t: &'a TensorOps,
    face: &'a mut D,
    tap: &'a mut dyn Tap,
) -> Pin<Box<dyn Future<Output = Result<Bytes, ModelError>> + Send + 'a>>
where
    D: crate::contract::DeviceClient + 'a,
{
    Box::pin(async move {
        let env = crate::env::EnvProvider::default();
        let perf = PerfCtx::of(&env);
        let mut ctx = EvalCtx {
            face,
            memo: std::collections::HashMap::new(),
            tap: Some(tap),
            arena: Vec::new(),
            env,
            arena_set: std::collections::HashSet::new(),
            block_users: std::collections::HashMap::new(),
            pending: std::collections::HashMap::new(),
            reclaim: false,
            perf,
            pool: None,
            tp: None,
            cpu_pending: std::collections::HashMap::new(),
            htod_slab: None,
            htod_cursor: 0,
            htod_off: std::collections::HashMap::new(),
            slab_leak: None,
            htod_watermark: crate::tensor::next_node_id(),
            htod_n_slab: 0,
            htod_n_old: 0,
        };
        _eval_rec(t, &mut ctx).await
    })
}

/// 求值上下文(CSE 备忘录 + 后端句柄 + 观测者)
/// **律检查（诊断面，2026-12-06）**：`OWL_LAW_KERNELS` = 逗号分隔的核名前缀。
///
/// 命中前缀 ⇒ 发射后**立刻**回读输出，数非有限并打印（含 min/max 与块 id）。
/// 为什么需要它：`KernelSpec::LAWS` 里写着 `Law::OutputFinite`，但
/// `Exec::sample_stats` **一个调用者都没有** —— 律只写在声明里，运行期从不判。
/// L4 的 NaN 需要"第一个产非有限的核"这个事实，光看层输出只能二分。
///
/// 代价 = 命中核的一次 D2H（只用于诊断，前缀精确到 `ple.` 这种粒度）。
/// 前缀命中判定（`OWL_LAW_KERNELS`；缺省空 = 全关）。
fn law_prefixes() -> &'static [String] {
    use std::sync::OnceLock;
    static PREFIXES: OnceLock<Vec<String>> = OnceLock::new();
    PREFIXES.get_or_init(|| {
        owl_shared::env_reader::str_or("OWL_LAW_KERNELS", "")
            .split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect()
    })
}

fn law_hits(name: &str) -> bool {
    law_prefixes().iter().any(|p| name.starts_with(p.as_str()))
}

/// 诊断：命中律检查的核，输出块用**零初始化**分配。
///
/// 判据用途：坏跑里 conv 输出「全 NaN」有两种可能 ——
/// (a) 核没写这块（几何/发射坏了）⇒ 零化后读到**全 0**；
/// (b) 核写了 NaN（输入/权重脏）⇒ 零化后仍**全 NaN**。
fn law_zero_for(name: &str) -> bool {
    owl_shared::env_reader::flag("OWL_LAW_ZERO") && law_hits(name)
}

async fn law_check<D: crate::contract::DeviceClient>(
    ctx: &mut EvalCtx<'_, D>,
    name: &str,
    out: &Bytes,
    n_elems: usize,
    dtype: Dtype,
    geom: Option<(usize, usize, usize, usize, usize)>, // (gx,gy,by,elems_out,ins)
    parents: &[(Bytes, Dtype, usize)],
) -> Result<(), ModelError> {
    if !law_hits(name) {
        return Ok(());
    }
    let esz = dtype.size_bytes();
    let n_bytes = out.len.min(n_elems) * esz;
    if n_bytes == 0 {
        return Ok(());
    }
    ctx.flush_batch().await?;
    let mut buf = vec![0u8; n_bytes];
    ctx.face.dtoh(out, &mut buf).await?;
    let mut nonfinite = 0usize;
    let (mut mn, mut mx) = (f32::INFINITY, f32::NEG_INFINITY);
    let mut first_bad: Option<(usize, f32)> = None;
    for (i, c) in buf.chunks_exact(esz).enumerate() {
        let v = match dtype {
            Dtype::F16 => half::f16::from_le_bytes([c[0], c[1]]).to_f32(),
            Dtype::BF16 => half::bf16::from_le_bytes([c[0], c[1]]).to_f32(),
            Dtype::F32 => f32::from_le_bytes([c[0], c[1], c[2], c[3]]),
            // 索引表（selection/valid）也要能查：按值看 min/max 与块 id。
            Dtype::U32 => u32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f32,
            Dtype::U8 => c[0] as f32,
            _ => return Ok(()),
        };
        if v.is_finite() {
            mn = mn.min(v);
            mx = mx.max(v);
        } else {
            nonfinite += 1;
            if first_bad.is_none() {
                first_bad = Some((i, v));
            }
        }
    }
    let g = match geom {
        Some((gx, gy, by, eo, ni)) => {
            format!(" grid=({gx},{gy}) block.y={by} 期望行数={eo} 入参={ni}")
        }
        None => String::new(),
    };
    let head: Vec<String> = buf
        .chunks_exact(esz)
        .take(3)
        .map(|c| match dtype {
            Dtype::F16 => format!("{:.3e}", half::f16::from_le_bytes([c[0], c[1]]).to_f32()),
            Dtype::F32 => format!("{:.3e}", f32::from_le_bytes([c[0], c[1], c[2], c[3]])),
            _ => "-".into(),
        })
        .collect();
    if nonfinite > 0 {
        let (i, v) = first_bad.unwrap_or((0, 0.0));
        owl_shared::log_warn!(
            "law",
            "**{name}** 输出非有限 {nonfinite}/{}（首 idx={i} val={v}；有限值 [{mn:.2e},{mx:.2e}]；blk={}；head={head:?}{g}）",
            n_elems,
            out.id
        );
    } else {
        owl_shared::log_info!(
            "law",
            "{name} 输出有限 [{mn:.2e},{mx:.2e}]（{} elems，blk={}；head={head:?}{g}）",
            n_elems,
            out.id
        );
    }
    // ── 输入块账（命中即打；用来分辨"输入脏"还是"输出没写对"）──
    if nonfinite > 0 || owl_shared::env_reader::flag("OWL_LAW_DUMP_IN") {
        let mut line = String::from("入参:");
        for (i, (b, dt, nelem)) in parents.iter().enumerate() {
            // 权重/常量叶子的句柄 `len` 恒 0（线格式只带 dtype/rank）⇒ 元素数
            // 必须取**声明 shape**，不能用块句柄。
            let n_el = *nelem;
            if n_el == 0 || n_el > (1 << 22) {
                line.push_str(&format!(" #{i}(skip n={n_el})"));
                continue;
            }
            let esz = dt.size_bytes();
            let mut ib = vec![0u8; n_el * esz];
            ctx.flush_batch().await?;
            ctx.face.dtoh(b, &mut ib).await?;
            let mut nf = 0usize;
            let (mut mn, mut mx) = (f32::INFINITY, f32::NEG_INFINITY);
            let mut head = Vec::new();
            for (k, c) in ib.chunks_exact(esz).enumerate() {
                let v = match dt {
                    Dtype::F16 => half::f16::from_le_bytes([c[0], c[1]]).to_f32(),
                    Dtype::BF16 => half::bf16::from_le_bytes([c[0], c[1]]).to_f32(),
                    Dtype::F32 => f32::from_le_bytes([c[0], c[1], c[2], c[3]]),
                    // **整型入参按值打印**（2026-12-14）：旧形一律当 NaN ⇒
                    // 「U32 257 elems 全 NaN」是假象（selection/off/valid 这类
                    // 索引表全被误报，把 A1 引到专家 GEMM 的 padding 行）。
                    Dtype::U32 => u32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f32,
                    Dtype::U8 => c[0] as f32,
                    _ => f32::NAN,
                };
                // 索引表用 `-1`(=u32::MAX→f32 4.29e9) 当哨兵 ⇒ 统计时跳过，
                // 否则"真实最大下标"被哨兵吃掉（A1 定位要的就是真实最大下标）。
                let sentinel = *dt == Dtype::U32 && v > 4.0e9;
                if v.is_finite() && !sentinel {
                    mn = mn.min(v);
                    mx = mx.max(v);
                } else if !v.is_finite() {
                    nf += 1;
                }
                if k < 3 {
                    head.push(format!("{v:.3e}"));
                }
            }
            // **判决面落盘**（A1）：小 U32 表（valid/indptr 等）原样写到 dump 根下
            // `kdbg/`（目录由 `probe_path_in` 负责建），逐行看"哪些行不是本 chunk 的"。
            let dumpable = (*dt == Dtype::U32 && n_el <= (1 << 21))
                || (*dt == Dtype::F16
                    && owl_shared::env_reader::flag("OWL_LAW_DUMP_F16")
                    && n_el <= (4 << 20));
            if dumpable {
                // **TEMP A6**：加发射序号（否则同名逐 launch 覆盖，只剩最后一发）
                static SEQ: std::sync::atomic::AtomicU64 =
                    std::sync::atomic::AtomicU64::new(0);
                let sq = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let file = format!("law-{name}-in{i}-{}-{:05}.bin", b.id, sq);
                match owl_shared::probe_io::probe_path_in("kdbg", &file)
                    .and_then(|p| owl_shared::file_loader::write(p, &ib))
                {
                    Ok(()) => {}
                    Err(e) => owl_shared::log_warn!("law", "入参落盘失败 {file}: {e}"),
                }
            }
            line.push_str(&format!(
                " #{i}({dt:?} {n_el} elems blk={} 非有限={nf} [{mn:.2e},{mx:.2e}] head={head:?})",
                b.id
            ));
        }
        owl_shared::log_debug!("law", "{line}");

    }
    Ok(())
}

struct EvalCtx<'a, D> {
    face: &'a mut D,
    memo: std::collections::HashMap<u64, Bytes>,
    /// 观测面(interpreter-tap.md;None = 零开销直通)
    tap: Option<&'a mut dyn Tap>,
    /// 本求值新建块 id 表(E2a 竞技场;Htod/Alloc/launch 输出在创建时登记,
    /// CSE 命中/Reshape 透传/Block 叶不登记)。scoped 口径下回收候选源。
    arena: Vec<u64>,
    /// 竞技场成员速查(中途回收/free 守卫;与 arena 同内容)
    arena_set: std::collections::HashSet<u64>,
    /// 每块被存活节点引用计数(track_new=1;透传臂 +1;节点死亡 -1,
    /// 归零且竞技场原生 → 中途 free)
    block_users: std::collections::HashMap<u64, usize>,
    /// 每节点剩余消费者数(预波;scoped 独占,reclaim=false 时为空)
    pending: std::collections::HashMap<u64, usize>,
    /// 活性中途回收开关(scoped = true;plain/tap 保历史语义)
    reclaim: bool,
    /// 性能面(level 入口读一次;热路径零全局查询)
    perf: PerfCtx,
    /// 解释器执行环境(EnvProvider;默认 = Cpu + 生产基线 —— Call 臂
    /// 对 Cpu 回退 face.op_env() 旧径,存量调用点零迁移)
    env: crate::env::EnvProvider,
    /// **块池**(P1″;`None` = 存量逐节点 alloc/free 路径不变)
    /// 只在 scoped(reclaim=true)入口装载 —— plain/multi/tap 口径
    /// (图捕获面)零改动:捕获窗分配会烙进图,不能改分配模式。
    pool: Option<PoolRef<'a>>,
    /// **张量并行上下文**(S4 ③';`None` = 单卡)。解释器在求值尾部按节点的
    /// [`TensorOps::tp_role`](crate::tensor::TensorOps::tp_role) 标记统一追加
    /// allreduce(层只给标记,不构造通信节点 —— 用户裁决 2026-10-17)。
    tp: Option<crate::module::TpCtx>,
    /// **CPU share pending**（P2）：key = `CpuShareSubmit` 节点 id。
    /// submit 把 CPU job 挂这里，finish 收割；只活在单次 eval 内。
    cpu_pending: std::collections::HashMap<u64, CpuPending>,
    /// **本 eval 的小表 Htod 场地**（PP 段间流水，2026-12-16）。
    /// `None` = 老路径（逐节点 `HtodChunk` + 等回执）。
    htod_slab: Option<HtodSlab>,
    /// 场地 bump 游标（字节；每次 eval 从 0 起）。
    htod_cursor: usize,
    /// **场地档 Htod 节点的字节偏移**（node id → 场地内偏移）。
    ///
    /// 为什么需要侧表：块句柄 `Bytes` 不携带偏移（偏移是**实参面**的事实，
    /// 由 `Arg::block_slice` 合成）。`Op::Htod` 的偏移只有在**求值时**才知道
    /// （bump 分配）⇒ 记在这里，消费面建实参时查。
    htod_off: std::collections::HashMap<u64, usize>,
    /// **跨 eval 场地泄漏标记**（护栏）：置位后父块循环结束时**响亮报错**
    /// （`Arg` 面无法表达错误，故先记在这里、出循环统一拒）。
    slab_leak: Option<String>,
    /// 本次 eval 开始时的新节点 id 水位：`id >= watermark` 才允许进 htod 场地
    /// （跨 eval 的节点进场地会丢掉偏移，见 `tensor::next_node_id` 的注）。
    htod_watermark: u64,
    /// TMP-DIAG：本 eval 里走场地 / 老路的 Htod 节点数
    htod_n_slab: usize,
    htod_n_old: usize,
}

/// **每 chunk 小表 Htod 场地**（引擎侧 `HtodSlabBlocks` 的借用描述）。
///
/// `Op::Htod` 命中本场地时：bump 占位 + [`DeviceClient::write_bytes_on_queued`]
/// 记账式写入（**不等回执**；同流 FIFO 已结构性保序，错误由 chunk 边界的
/// `settle_pending_writes` 响亮上抛）⇒ 一个 chunk 内二十多个 Htod 不再每拍
/// 把设备排空一次。超出容量 ⇒ 该节点**回落**老路径（不静默截断）。
#[derive(Clone)]
pub struct HtodSlab {
    /// 持久块（引擎池所有；本 eval 只借句柄）
    pub block: Bytes,
    /// 字节容量
    pub cap: usize,
}

/// **块池的所有权形态**（2026-12-16 持久池）。
///
/// - `Owned` = 本次 eval 自建（旧口径，eval 结束即真 free 抽干）；
/// - `Borrowed` = **引擎持有的跨 eval 池**（prefill 连续 chunk）⇒ eval 收尾只
///   `recycle()`（纯 host、零命令）把租出的块挪回空闲表。
///
/// 为什么要持久化：解释器是**递归 boxed future**（`_eval_rec` 每节点
/// `Box::pin`）⇒ 每有一次真往返（alloc/htod/flush）就要从根重 poll 整条链，
/// 代价 ≈ `往返数 × 链深`。池每 chunk 从零起 ⇒ 每 chunk 七十多次真 alloc ⇒
/// 主机时间 ≈ 一整个 eval 的量级（实测 chunk512 的 stage0 66 ms）。
pub enum PoolRef<'a> {
    Owned(BlockPool),
    Borrowed(&'a mut BlockPool),
}

impl PoolRef<'_> {
    #[inline]
    fn get_mut(&mut self) -> &mut BlockPool {
        match self {
            PoolRef::Owned(p) => p,
            PoolRef::Borrowed(p) => p,
        }
    }
}

/// 一次 CPU share 提交的待收割账。
struct CpuPending {
    pool: Arc<CpuPool>,
    /// `(token_row, route_weight)`，序 = job 提交序 / 每个 job 的 out 行序。
    rows: Vec<(u32, f32)>,
}

impl<'a, D> EvalCtx<'a, D>
where
    D: crate::contract::DeviceClient,
{
    /// 新块登记:竞技场 + 成员速查 + 块归属 = 1。
    /// 池命中会复用**已登记**的 id(它本就在 arena 里)⇒ 只在首次见到该 id
    /// 时推 arena,避免候选表出现重复项(重复项不会错值,但会令
    /// `srv.count.free_blocks` / 候选表口径失真)。
    fn track_new(&mut self, id: u64) {
        owl_shared::slab_hint::live_diag::new_block();
        if self.arena_set.insert(id) {
            self.arena.push(id);
        } else {
            // **同一块被登记两次**(记账重复 ⇒ users 恒多 1 ⇒ 永不归还;诊断计数)
            owl_shared::slab_hint::live_diag::double_new(id, id, 0, self.memo.len());
        }
        let u = self.block_users.entry(id).or_insert(0);
        *u += 1;
        // 引用计数推送(诊断;"它凭什么是活的"面;探针关 = 零动作)
        owl_shared::slab_hint::probe_refs(id, *u, self.pending.get(&id).copied().unwrap_or(0));
    }

    /// **memo 写入单点**:登记节点值。
    fn memo_put(&mut self, node_id: u64, b: Bytes) {
        self.memo.insert(node_id, b);
    }

    /// 透传别名登记(Reshape/SlotWrite:节点共享父块;仅竞技场原生块)
    fn track_alias(&mut self, id: u64) {
        if self.arena_set.contains(&id) {
            let e = self.block_users.entry(id).or_insert(0);
            if *e > 0 {
                owl_shared::slab_hint::live_diag::alias_multi();
            }
            *e += 1;
            let u = *e;
            owl_shared::slab_hint::probe_refs(id, u, self.pending.get(&id).copied().unwrap_or(0));
        }
    }

    /// **提交累积批**(2026-10-21):把 `queue` 攒下的发射一次交给后端。
    ///
    /// 调用纪律(命令面:**队列非空时 `exec` 响亮拒**):本函数必须在任何
    /// "走单条命令"的动作(alloc/memset/free/htod/dtoh)之前调用 ——
    /// 否则那条命令会被前端拒(这正是我们要的:不隐式重排、不隐式多跑往返)。
    /// 空批 = 零往返(`flush` 内部判空)。
    async fn flush_batch(&mut self) -> Result<(), ModelError> {
        let r = self.face.flush().await?;
        for (i, o) in r.outcomes.into_iter().enumerate() {
            if let Err(e) = o {
                // 下标进日志;错误**原样上抛**(不包成 Msg —— 保住 is_fatal 分类)
                owl_shared::log_debug!("eval.batch", "累积批第 {i} 条命令失败:{e}");
                return Err(e);
            }
        }
        Ok(())
    }

    /// **发射一条核**(命令面唯一入口;2026-10-21)。
    ///
    /// 分档判据 = **本口径有没有块池**:
    /// - 有池(scoped 生产档):逐节点 `alloc` 命中池 = 零命令 ⇒ 发射可以**攒**
    ///   进批,作用域收尾一次 `flush`(实测 48.0 → 28.0 µs/节点);
    /// - 无池(plain/tap/捕获档):每个节点前面必有一次真 `alloc`(单条命令),
    ///   批长恒 1 —— 硬攒只会多一次信封开销(实测 +7%),故走单条。
    ///
    /// 这条判据不改变**顺序承诺**:两条路的命令序都与源码顺序一致。
    async fn emit_launch(&mut self, msg: owl_iface::contract::LaunchMsg) -> Result<(), ModelError> {
        emit_launch_pooled(self.face, self.pool.is_some(), msg).await
    }

    /// **换流**(刀 B):与 [`Self::emit_launch`] 同档 —— 池化入口入批
    /// (批内保序 ⇒ 换流点不丢),否则一次往返。
    async fn emit_route(&mut self, sid: u8) -> Result<(), ModelError> {
        if self.pool.is_some() {
            self.face.queue(DevCommand::Route { sid })?;
            Ok(())
        } else {
            self.face.launch_route(sid).await
        }
    }

    /// **合流**(刀 B):同 [`Self::emit_route`]。
    async fn emit_join(&mut self) -> Result<(), ModelError> {
        if self.pool.is_some() {
            self.face.queue(DevCommand::Join)?;
            Ok(())
        } else {
            self.face.launch_join().await
        }
    }

    /// 输出块获取(**块池面**;P1″):命中池 = **零命令**复用死块;
    /// 未命中 = 落 server 真分配并登记容量。
    /// `zeroed`(`Op::Zeros` 语义)在命中时必须补一次设备侧 memset ——
    /// 池块内容 = 上一位使用者的旧值(契约:Zeros 即零化)。
    /// **不在此登记竞技场**:`track_new` 由调用方统一调用(单一拼写;
    /// 命中/未命中在调用方眼里都是「一个新输出块」)。
    /// 块获取(真分配或池命中)。
    ///
    /// `name` = **分配点点名**(全量记名纪律;传给 `face.alloc` ⇒ 服务端块账房
    /// `BlockEntry.name` ⇒ OOM 现场按名清单)。池**命中**分支无需记名:块 id 不变
    /// ⇒ 账房里的名字仍是该块**首次出生**时那一次(块身份与"这个槽位是干什么的"
    /// 语义未变 —— 同一张图的同一个槽)。
    async fn alloc_out(
        &mut self,
        dtype: Dtype,
        n_elems: usize,
        zeroed: bool,
        name: &str,
    ) -> Result<Bytes, ModelError> {
        // **诊断探针：全量零化分配**（`OWL_ZERO_ALLOC=1`；2026-12-16 NaN 案）。
        //
        // 判据（一条 boot 二选一）：池块内容 = 上一位使用者的旧值 ⇒ 任何
        // **没写满输出**的节点读到的就是脏值（本案脏值位型恰是 0x7fff = f16 NaN）。
        // 把**每次**输出块都先零化：NaN 消失 ⇒ 结论「读了未写的脏内存」；
        // NaN 照旧 ⇒ 结论「算出来的 NaN」（与写覆盖无关）。
        // 生产恒关（`zeroed` 语义不变：`Op::Zeros` 之外零成本）。
        let zeroed = zeroed || zero_alloc_probe();
        let n_bytes = n_elems * dtype.size_bytes();
        let hit = self.pool.as_mut().and_then(|p| p.get_mut().take(n_bytes));
        if let Some(id) = hit {
            // 池命中**必须照样计入 slab_hint 计量**(与 server 真分配侧同口径):
            // 捕获 slab 的定量靠 GraphPlan warmup dry-run 计量闭包需求,而捕获窗
            // 走 plain 入口(pool=None)⇒ 若命中不计,量得的 slab 会**偏小**,
            // 捕获当场炸「捕获 slab 耗尽」(2026-10-14 实测:27B spec-dflash 开池
            // 即 boot 失败,slab 7.69MB 差 81KB)。计量语义 = 闭包需求,与"是否复用"无关。
            owl_shared::slab_hint::meter_add(n_bytes as u64);
            // 块尚未按形状定形:rank = 0(未定形;dtype 已知)——
            // 视图事实由调用点(张量节点)在发射时给出
            let b = Bytes::new(id, n_elems, dtype, 0);
            if zeroed {
                // memset 是单条命令 ⇒ 先提交排着的发射(保序 + 命令面纪律)
                self.flush_batch().await?;
                self.face.memset_zero(&b, n_bytes).await?;
            }
            return Ok(b);
        }
        // 真分配 = 单条命令 ⇒ 先提交排着的发射(否则被命令面拒,且顺序会错)
        let _t0 = std::time::Instant::now();
        self.flush_batch().await?;
        let _t1 = std::time::Instant::now();
        // **按尺寸类真分配**（2026-12-16）：块容量 ≥ 类 ⇒ 池的类匹配永远安全，
        // 且末块(t 不同)能直接复用中间块的块（见 `planner::size_class`）。
        let (cap_bytes, n_alloc) = match self.pool.as_ref() {
            Some(_) => {
                let cap = crate::interpreters::planner::size_class(n_bytes);
                (cap, (cap / dtype.size_bytes()).max(1))
            }
            None => (n_bytes, n_elems),
        };
        let b = if zeroed {
            self.face.alloc(dtype, n_alloc, name).await?
        } else {
            self.face.alloc_uninit(dtype, n_alloc, name).await?
        };
        ev_rec("ev.alloc.flush", _t1 - _t0);
        ev_rec("ev.alloc.alloc", _t1.elapsed());
        if let Some(p) = self.pool.as_mut() {
            p.get_mut().register(b.id, cap_bytes);
        }
        // **容量按类、声明按逻辑**：`len` 是本节点的元素数，被上层当形状宽度用
        // （`graph_plan::eval_current` 的「归约 N 元素 ≠ 声明 want」门就直接比它）。
        // 类容量只登记进池的 free 表（`register`），不进声明面 ——
        // 与池命中分支同口径（那里本来就是「拿大块、声明逻辑长度」）。
        Ok(if n_alloc == n_elems {
            b
        } else {
            Bytes::new(b.id, n_elems, dtype, b.rank)
        })
    }

    /// 归还一个已死块(DAG 上再无消费者):入池 = **零命令**;否则真 free。
    async fn release_block(&mut self, id: u64) -> Result<(), ModelError> {
        if self.pool.as_mut().is_some_and(|p| p.get_mut().give_back(id)) {
            return Ok(());
        }
        owl_shared::slab_hint::live_diag::freed();
        // 真归还 = 单条命令 ⇒ 先把引用该块的发射提交掉(否则 free 会插到它们前面)
        self.flush_batch().await?;
        self.face.free(&[id]).await
    }

    /// 收尾:抽干池,**一条批量 free**(替代 N 条逐块 free)。
    async fn flush_pool(&mut self) -> Result<(), ModelError> {
        // 先提交累积批(池块要被 free ⇒ 引用它们的发射必须已入设备流)
        self.flush_batch().await?;
        let Some(mut pref) = self.pool.take() else {
            return Ok(());
        };
        // `Owned` = 抽干真 free（旧口径）；`Borrowed` = 保留空闲表（跨 eval 复用，
        // 零命令）+ 在租块交还调用方（它按 arena/candidates 真 free）。
        let (ids, st) = match &mut pref {
            PoolRef::Owned(p) => (p.drain(), p.stats()),
            PoolRef::Borrowed(p) => {
                p.hand_over_live();
                (Vec::new(), p.stats())
            }
        };
        if st.hit + st.miss > 0 {
            // 池账落 metrics(counters 级;`/debug/metrics/interp.pool.`)
            perf_cnt("interp.pool.hit", st.hit);
            perf_cnt("interp.pool.miss", st.miss);
            perf_cnt("interp.pool.in_pool", st.in_pool);
            perf_cnt("interp.pool.spilled", st.spilled);
            perf_cnt("interp.pool.flush_blocks", st.flush_blocks);
            perf_cnt("interp.pool.peak_cached_bytes", st.peak_cached_bytes as u64);
        }
        if !ids.is_empty() {
            self.face.free(&ids).await?;
        }
        Ok(())
    }
}

/// **发射一条核**(自由函数版:只借 `face`,不借整个 `EvalCtx`)。
///
/// 存在理由:`Op::Call` 的 TP allreduce 臂对 `ctx.tp` 持不可变借用,
/// `ctx.emit_launch(..)` 会借整个 `ctx`(冲突);这里只借 `face` 一个字段。
/// 判据同 [`EvalCtx::emit_launch`]:有块池 ⇒ 攒批;无池 ⇒ 单条(批长恒 1
/// 只多一次信封开销)。
async fn emit_launch_pooled<D: crate::contract::DeviceClient>(
    face: &mut D,
    pooled: bool,
    msg: owl_iface::contract::LaunchMsg,
) -> Result<(), ModelError> {
    if pooled {
        face.queue(DevCommand::Launch { msg })?;
        Ok(())
    } else {
        // 输出块 = 实参末位 Block(客户端侧已定),返回值无用
        let _ = face.launch(msg).await?;
        Ok(())
    }
}

/// 预波:每节点剩余消费者计数(每条入边 +1;根 +1 = 调用方持根)。
/// 迭代显式栈(DAG 可数千节点深,避开递归深度);visited 保证每节点
/// 处理一次,每条边在其消费节点的访问时计一次。
/// **多根 pending(边只数一次)**(2026-10-19 定谳;设计卷 §8.31)。
///
/// 旧口径 = 逐根 `count_pending(r)` 后**相加**。它对"副作用树"(roots 互不相交:
/// K0 写哑根 / encode,2026-10-10 的立项场景)是对的,但**对"根套根"错**:
/// `eval_root_and_q` 的 roots = `[hidden, q₁..qₙ]`,而 Q/tap 节点**就在 hidden 的
/// 子树里** ⇒ 共享子树的每条边被数 k 次,而执行只发生一次(节点求值 + memo)
/// ⇒ `pending` 恒定多算 ⇒ 活性回收的"归零"永不成立 ⇒ **中途一块都不还**。
///
/// 实测(B 轴档 27B prefill chunk 128):真回收 **14** 块 / 新块 1431;影子 arena
/// 峰值 2064 MiB ≈ 分配总量 2.0 GB(逐名同比例)⇒ 单 chunk 激活面 ≈ 48 层全摊。
/// 修后同一档峰值应回到"峰值活跃集"量级(1–3 层)。
///
/// 不变量:**一张图数边一次**(每个节点只贡献自己的 `parents`),每个根另 +1
/// (调用方持根 ⇒ 根永不中途回收 —— Q 槽/回灌面在 eval 结束后才读它们)。
fn count_pending_multi(roots: &[&TensorOps]) -> std::collections::HashMap<u64, usize> {
    let mut pending: std::collections::HashMap<u64, usize> = std::collections::HashMap::new();
    let mut visited = std::collections::HashSet::new();
    for r in roots {
        // 调用方持有的根:带 +1(与单根口径同律)
        *pending.entry(r.id).or_insert(0) += 1;
        let mut stack = vec![*r];
        while let Some(n) = stack.pop() {
            // **跨根共享 visited** ⇒ 同一节点只贡献一次边(修的就是这里)
            if !visited.insert(n.id) {
                continue;
            }
            for p in &n.parents {
                *pending.entry(p.id).or_insert(0) += 1;
                if !visited.contains(&p.id) {
                    stack.push(p);
                }
            }
        }
    }
    pending
}

/// 单根 pending(lease:多根走 [`count_pending_multi`])
#[allow(dead_code)]
fn count_pending(root: &TensorOps) -> std::collections::HashMap<u64, usize> {
    let mut pending: std::collections::HashMap<u64, usize> = std::collections::HashMap::new();
    let mut visited = std::collections::HashSet::new();
    let mut stack = vec![root];
    *pending.entry(root.id).or_insert(0) += 1;
    while let Some(n) = stack.pop() {
        if !visited.insert(n.id) {
            continue;
        }
        for p in &n.parents {
            *pending.entry(p.id).or_insert(0) += 1;
            if !visited.contains(&p.id) {
                stack.push(p);
            }
        }
    }
    pending
}

/// DAG 求值入口(装箱:async 递归要求;'b 短借用 reborrow)。
/// **CPU share 提交**（P2）：下载 x/route → pool.submit → 上传 masked route。
async fn eval_cpu_submit<D: crate::contract::DeviceClient>(
    ctx: &mut EvalCtx<'_, D>,
    node_id: u64,
    share: &CpuShareLayer,
    t: usize,
    k: usize,
    h: usize,
    vals: &[Bytes],
    weights_off: usize,
    ids_off: usize,
) -> Result<Bytes, ModelError> {
    if vals.len() != 3 {
        return Err(ModelError::Msg(format!(
            "CpuShareSubmit: parents={}（需要 [x16, weights, ids]）",
            vals.len()
        )));
    }
    let entries = t
        .checked_mul(k)
        .ok_or_else(|| ModelError::Msg("CpuShareSubmit: T·K 溢出".into()))?;
    let x_len = t
        .checked_mul(h)
        .ok_or_else(|| ModelError::Msg("CpuShareSubmit: T·H 溢出".into()))?;

    // 先排空累积批：下面的 dtoh 是单条命令，队列非空会被命令面拒。
    ctx.flush_batch().await?;
    let mut xb = vec![0u8; x_len * 2];
    ctx.face.dtoh(&vals[0], &mut xb).await?;
    let mut wb = vec![0u8; entries * 4];
    ctx.face.dtoh_at(&vals[1], weights_off, &mut wb).await?;
    let mut ib = vec![0u8; entries * 4];
    ctx.face.dtoh_at(&vals[2], ids_off, &mut ib).await?;

    let mut x = Vec::with_capacity(x_len);
    for c in xb.chunks_exact(2) {
        x.push(half::f16::from_le_bytes([c[0], c[1]]).to_f32());
    }
    let mut weights = Vec::with_capacity(entries);
    for c in wb.chunks_exact(4) {
        weights.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
    }
    let mut ids = Vec::with_capacity(entries);
    for c in ib.chunks_exact(4) {
        ids.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
    }

    let mut masked_w = weights.clone();
    let mut masked_ids = ids.clone();
    let mut by_expert: std::collections::BTreeMap<usize, Vec<usize>> =
        std::collections::BTreeMap::new();

    // CPU 只 rank0；最后一层 max_deferred=0 ⇒ 全部留给 GPU（GPU 子 bank
    // 仍可通过 copy 把 host 上的 expert 搬进来）。
    if share.tp_rank == 0 && share.max_deferred > 0 {
        let mut deferred = vec![0usize; t];
        for (i, &id) in ids.iter().enumerate() {
            if !id.is_finite() || id < 0.0 {
                continue;
            }
            let expert = id as usize;
            if expert < share.gpu_experts {
                continue;
            }
            let row = i / k;
            if row >= t || deferred[row] >= share.max_deferred {
                continue;
            }
            deferred[row] += 1;
            // GPU 侧用 dummy 0 + weight 0：当前 combine 对 -1 会读未初始化
            // 的 dispatch 位置，不能像 SGLang 那样直接置 -1。
            masked_w[i] = 0.0;
            masked_ids[i] = 0.0;
            by_expert.entry(expert).or_default().push(i);
        }
    }

    let mut pending_rows = Vec::new();
    let mut jobs = Vec::new();
    if !by_expert.is_empty() {
        let x_arc = Arc::new(x);
        for (expert, entries_of_expert) in by_expert {
            let token_rows: Vec<usize> = entries_of_expert.iter().map(|&i| i / k).collect();
            for &i in &entries_of_expert {
                pending_rows.push(((i / k) as u32, weights[i]));
            }
            let job = CpuJob::new(
                share.layer,
                expert,
                share.ptrs,
                Arc::clone(&x_arc),
                token_rows,
            )
            .map_err(ModelError::Msg)?;
            jobs.push(job);
        }
        share.pool.submit(jobs).map_err(ModelError::Msg)?;
        ctx.cpu_pending.insert(
            node_id,
            CpuPending {
                pool: Arc::clone(&share.pool),
                rows: pending_rows,
            },
        );
    }

    let mut packed = Vec::with_capacity(2 * entries * 4);
    for v in masked_w.iter().chain(&masked_ids) {
        packed.extend_from_slice(&v.to_le_bytes());
    }
    let shape = vec![2 * entries];
    let b = ctx
        .face
        .htod_on(
            UpStream::Compute,
            Dtype::F32,
            &shape,
            &packed,
            "cpu-share.mask",
        )
        .await?;
    ctx.track_new(b.id);
    Ok(b)
}

/// **CPU share 收割**（P2）：等 CPU → GPU out + Σ weight·cpu → F16。
async fn eval_cpu_finish<D: crate::contract::DeviceClient>(
    ctx: &mut EvalCtx<'_, D>,
    _share: &CpuShareLayer,
    t: usize,
    k: usize,
    h: usize,
    vals: &[Bytes],
    submit_id: u64,
) -> Result<Bytes, ModelError> {
    let Some(pending) = ctx.cpu_pending.remove(&submit_id) else {
        // 没有 CPU job（rank1 / max_deferred=0 / 全 GPU）：透传 GPU 结果。
        return Ok(vals[0].clone());
    };
    let done = pending.pool.wait().map_err(ModelError::Msg)?;
    if done.is_empty() {
        return Ok(vals[0].clone());
    }
    if vals.len() != 2 {
        return Err(ModelError::Msg(format!(
            "CpuShareFinish: parents={}（需要 [gpu_out, submit]）",
            vals.len()
        )));
    }
    let n = t
        .checked_mul(h)
        .ok_or_else(|| ModelError::Msg("CpuShareFinish: T·H 溢出".into()))?;
    ctx.flush_batch().await?;
    let mut gb = vec![0u8; n * 2];
    ctx.face.dtoh(&vals[0], &mut gb).await?;
    let mut out = Vec::with_capacity(n);
    for c in gb.chunks_exact(2) {
        out.push(half::f16::from_le_bytes([c[0], c[1]]).to_f32());
    }

    let mut cursor = 0usize;
    for d in done {
        if d.token_rows.len() * h != d.out.len() {
            return Err(ModelError::Msg(format!(
                "CpuShareFinish: job({}) 输出 {} 行×{h} ≠ {}",
                d.expert,
                d.token_rows.len(),
                d.out.len()
            )));
        }
        for (row, chunk) in d.token_rows.iter().zip(d.out.chunks_exact(h)) {
            let Some(&(pending_row, w)) = pending.rows.get(cursor) else {
                return Err(ModelError::Msg("CpuShareFinish: pending 行数不足".into()));
            };
            cursor += 1;
            if pending_row as usize != *row {
                return Err(ModelError::Msg(format!(
                    "CpuShareFinish: pending row {pending_row} ≠ job row {row}"
                )));
            }
            let base = *row * h;
            for (c, &v) in chunk.iter().enumerate() {
                out[base + c] += w * v;
            }
        }
    }
    if cursor != pending.rows.len() {
        return Err(ModelError::Msg(format!(
            "CpuShareFinish: pending 行数 {} ≠ 收割 {cursor}",
            pending.rows.len()
        )));
    }
    let mut bytes = Vec::with_capacity(n * 2);
    for v in out {
        bytes.extend_from_slice(&half::f16::from_f32(v).to_le_bytes());
    }
    let shape = vec![t, h];
    let b = ctx
        .face
        .htod_on(
            UpStream::Compute,
            Dtype::F16,
            &shape,
            &bytes,
            "cpu-share.out",
        )
        .await?;
    ctx.track_new(b.id);
    Ok(b)
}

fn _eval_rec<'a, 'b, D>(
    t: &'a TensorOps,
    ctx: &'b mut EvalCtx<'a, D>,
) -> Pin<Box<dyn Future<Output = Result<Bytes, ModelError>> + Send + 'b>>
where
    D: crate::contract::DeviceClient + 'a,
    D: Send,
{
    Box::pin(_eval_node(t, ctx))
}

async fn _eval_node<'a, D>(t: &'a TensorOps, ctx: &mut EvalCtx<'a, D>) -> Result<Bytes, ModelError>
where
    D: crate::contract::DeviceClient,
{
    // **单步/粘滞调试门**(2026-10-14;`step_gate!` 不带 feature 时为空展开):
    // 放在 CSE 判定**之前** ⇒ "一步 = 一次节点访问"(含命中),行为可预测。
    // 见 owl_shared::stepgate 模块头(off/sticky/single + tx/rx 外部 step 信号)。
    owl_shared::step_gate!("interp.node").await;
    // CSE / DAG 求值(2026-09-26 定案):共享子树(如 DecoderLayer 的残差
    // h:既喃 ln2 又喃残差加)只求值一次 —— 无 CSE 则 mixer 的状态副作用
    // kernel(conv/delta)执行两遍,第二遍读到滑过的状态 → 语义破坏。
    // memo 键 = 节点 id(全局自增,克隆保留 → 同节点 = 同值)。
    if let Some(b) = ctx.memo.get(&t.id) {
        // 性能面:CSE 命中 = 白赚的节点(无计时样本 → counter 记)
        if owl_shared::metrics::PERF_BUILD && ctx.perf.level >= owl_shared::metrics::level::COUNTERS
        {
            perf_cnt("interp.count.cse_hit", 1);
        }
        return Ok(b.clone());
    }
    if let Some(e) = &t.err {
        let detail = format!("[毒值落地 @depth {}] {}", e.at_depth, e.detail);
        // Tap:Poison 事件(毒值节点无输出块,无 After;归约照旧 Err)
        if let Some(tap) = ctx.tap.as_deref_mut() {
            tap.on_poison(t.id, &detail);
        }
        return Err(ModelError::Msg(detail));
    }
    let mut vals: Vec<Bytes> = Vec::with_capacity(t.parents.len());
    let mut ins: Vec<Arg> = Vec::with_capacity(t.parents.len());
    ctx.slab_leak = None;
    for p in &t.parents {
        let b = _eval_rec(p, ctx).await?;
        // 刀1:切片视图父 → Arg::BlockSlice(ptr = 块首 + offset·esz);
        // 其余 → Arg::Block。偏移在节点声明期已含父链合成。
        let a = match &p.op {
            Op::SliceView { offset_elems } => Arg::block_slice(
                b.id,
                (offset_elems * p.dtype.size_bytes()) as u64,
                p.shape.iter().product::<usize>() as u64,
                p.dtype,
                p.shape.len() as u8,
            ),
            // **场地档 Htod 父**（2026-12-16）：偏移只在求值时才知道 ⇒ 查侧表
            // （与 `SliceView` 同一种实参形态；未进场地 = 普通块）。
            Op::Htod { .. } => match ctx.htod_off.get(&p.id).copied() {
                Some(off) => Arg::block_slice(
                    b.id,
                    off as u64,
                    p.shape.iter().product::<usize>() as u64,
                    p.dtype,
                    p.shape.len() as u8,
                ),
                // **跨 eval 场地泄漏 ⇒ 响亮拒**（2026-12-16 NaN 案的护栏）：
                // 该节点在**别的 eval** 里入过场地（登记表有它、同块），本次 eval
                // 的侧表却没有 ⇒ 只能按 offset 0 读，而 offset 0 是场地里**别的表**的
                // 字节（实测把 slots 当 cos/sin 用 ⇒ Inf/NaN）。宁可毒化这一轮。
                None => {
                    if let Some(off) = slab_reg_lookup(p.id, b.id) {
                        ctx.slab_leak.get_or_insert_with(|| {
                            format!(
                                "htod 场地跨 eval 泄漏：节点 {} 在别处入场地（块 {} 偏移 {}），\
                                 本次 eval 无偏移条目 —— 按 offset 0 读会把别的表当成本表\
                                 （2026-12-16 NaN 案同型）；请关掉该表的场地落位",
                                p.id, b.id, off
                            )
                        });
                    }
                    Arg::block(b.id, p.dtype, p.shape.len() as u8)
                }
            },
            // 事实 = **本父节点的视图**(dtype + shape 阶数),不是块句柄的标注 ——
            // 块句柄经 Reshape/SliceView 透传时会保留**底块**的标注(下面两臂已重定形)
            _ => Arg::block(b.id, p.dtype, p.shape.len() as u8),
        };
        vals.push(b);
        ins.push(a);
    }
    // **场地泄漏护栏**：父块循环里标记的跨 eval 场地复用**在这里响亮拒**
    // （`Arg` 面表达不了错误；宁可这一轮失败，也不按 offset 0 静默读错表）。
    if let Some(msg) = ctx.slab_leak.take() {
        return Err(ModelError::Msg(msg));
    }

    // C1 边界断言:非 Block 父节点的块账长 = 声明元素数(Block 叶子 len=0 无
    // 语义;SliceView 父 = 块首切片,账长 = 父块全长,不在此检)。维度推导
    // 一律不用 len(见下方各分支)。
    //
    // 门谓词 = 仓内统一 `PERF_BUILD`(2026-10-17 审查 §六轮:原 `cfg!(debug_assertions)`
    // 是**第二套谓词**;`PERF_BUILD = debug_assertions ∨ feature=perf` ⇒ 非 perf 的
    // release 里整段常量折叠(逐字节零成本),而 `--features perf` 能在 release 档
    // 打开这类账本检查 —— 与 `cuda/state.rs` 的既有用法同源)。
    if owl_shared::metrics::PERF_BUILD {
        for (i, (p, b)) in t.parents.iter().zip(&vals).enumerate() {
            if matches!(p.op, Op::SliceView { .. }) {
                continue;
            }
            let want: usize = p.shape.iter().product();
            if b.len != 0 && b.len != want {
                panic!(
                    "[C1] 块账长 != 声明元素数: node {} op {:?} parent#{i} id {} op {:?} 声明 {:?} 账长 {}",
                    t.id, t.op, p.id, p.op, p.shape, b.len
                );
            }
        }
    }

    let dtype = t.dtype;
    let shape = t.shape.clone();
    let n_elems: usize = shape.iter().product::<usize>();
    let n_bytes = n_elems * dtype.size_bytes();

    // ── 性能面:本节点**排他**宿主计时 ─────────────────────────────
    // 起表点在本行(父递归/ins 构造已完成)⇒ 样本 = 该节点自身的宿主成本;
    // 包住子节点的账留给外层(调用树由报告按 tag 层次承担)。
    let perf = ctx.perf;
    let t_node = if perf.host() {
        Some(std::time::Instant::now())
    } else {
        None
    };
    // 类名先按内建词表;`Call` 臂 resolve 后用**核名**覆写(登记表有界集)
    let mut class: &'static str = builtin_class(&t.op);

    let out: Bytes = match &t.op {
        Op::Htod { bytes } => {
            // **参数面走 COMPUTE 流**(2026-10-17;用户裁决):图/核的输入叶子
            // (pos/slots/lens/id/gdn_slot/fi_* 等)与消费它的发射同流 FIFO ⇒
            // 结构上不再依赖"等回执"的时序运气(H2D 流忙时必翻车的那类竞态)。
            // 大批量(权重/装载材料)仍走 H2D:不占计算流。
            const ARG_PLANE_MAX_BYTES: usize = 64 << 10;
            let stream = if n_bytes <= ARG_PLANE_MAX_BYTES {
                owl_iface::contract::UpStream::Compute
            } else {
                owl_iface::contract::UpStream::H2d
            };
            // **场地档**（PP 段间流水，2026-12-16）：小表写进持久场地并记账式
            // 发起（不等回执）—— 一个 chunk 内二十多个 Htod 不再每拍把设备
            // 排空一次。字节 alignment = 8（2/4 字节 dtype 均可整除）。
            //
            // 块句柄 = 场地块（**不由本 eval 拥有** ⇒ 不 `track_new`，收尾不还）；
            // 字节偏移记在 `ctx.htod_off[node]`，由**消费面的实参构造**合成
            // `Arg::block_slice`（与 `Op::SliceView` 同一套机制）。
            let mut placed: Option<(u64, usize)> = None;
            if let Some(slab) = ctx.htod_slab.as_ref() {
                let off = ctx.htod_cursor.next_multiple_of(8);
                if stream == owl_iface::contract::UpStream::Compute
                    && off + bytes.len() <= slab.cap
                    // **只收本次 eval 内新建的节点**：跨 eval 的节点（turn 域行表
                    // 如 VLM cos/sin）进场地后，消费面的侧表查不到偏移 ⇒ 核按
                    // offset 0 读到场地头部（实测把 slots 当 cos 用 ⇒ Inf/NaN）。
                    && t.id >= ctx.htod_watermark
                {
                    ctx.htod_cursor = off + bytes.len();
                    placed = Some((slab.block.id, off));
                }
            }
            // **场地归属取证**（`OWL_HTOD_TRACE=1`）：每个 Htod 落在哪块场地、
            // 哪个偏移、哪个 eval（scope 标签）。跨 eval 共用同一块场地 + 各自
            // 从 0 排布 ⇒ 后一次会覆写前一次（2026-12-16 NaN 案的待验假设）。
            if owl_shared::env_reader::flag("OWL_HTOD_TRACE") {
                eprintln!(
                    "[htod-slab] id={} bytes={} placed={:?} scope={} cursor={} slab_cap={}",
                    t.id,
                    bytes.len(),
                    placed,
                    nan_scope(),
                    ctx.htod_cursor,
                    ctx.htod_slab.as_ref().map(|s| s.cap).unwrap_or(0),
                );
            }
            let t_fl = std::time::Instant::now();
            ctx.flush_batch().await?;
            ev_rec("ev.flush", t_fl.elapsed());
            let t_h = std::time::Instant::now();
            match placed {
                Some((id, off)) => {
                    let blk = ctx
                        .htod_slab
                        .as_ref()
                        .map(|s| s.block.clone())
                        .ok_or_else(|| ModelError::Msg("Htod 场地:已占位但槽消失".into()))?;
                    ctx.face
                        .write_bytes_on_queued(stream, &blk, off, bytes.clone())
                        .await?;
                    ev_rec("ev.htod.slab", t_h.elapsed());
                    if off != 0 {
                        ctx.htod_off.insert(t.id, off);
                    }
                    slab_reg_insert(t.id, id, off);
                    ctx.htod_n_slab += 1;
                    Bytes::new(id, n_elems, dtype, shape.len() as u8)
                }
                None => {
                    let b = ctx
                        .face
                        .htod_on(stream, dtype, &shape, bytes, class)
                        .await?;
                    ev_rec("ev.htod", t_h.elapsed());
                    ctx.track_new(b.id);
                    ctx.htod_n_old += 1;
                    b
                }
            }
        }
        Op::Zeros => {
            let b = ctx
                .alloc_out(dtype, n_elems, true, class)
                .await?
                .view(dtype, shape.len() as u8);
            owl_shared::slab_hint::probe_name(b.id, class);
            ctx.track_new(b.id);
            b
        }
        // 无清零分配(scratch;内容未定义 —— 契约见 `Op::Uninit`)
        Op::Uninit => {
            let b = ctx
                .alloc_out(dtype, n_elems, false, class)
                .await?
                .view(dtype, shape.len() as u8);
            owl_shared::slab_hint::probe_name(b.id, class);
            ctx.track_new(b.id);
            b
        }
        // **CPU share host-op**（P2；只许 eager/graph=false）。
        Op::CpuShareSubmit { share, t: tt, k, h } => {
            // weights/ids 通常是 route 平面 `[2,T·K]` 的 SliceView；
            // `vals` 是整块句柄，dtoh 必须显式带上切片字节偏移。
            let off = |p: &TensorOps| match &p.op {
                Op::SliceView { offset_elems } => *offset_elems * Dtype::F32.size_bytes(),
                // 场地档 Htod：偏移只在求值时确定（侧表）
                Op::Htod { .. } => ctx.htod_off.get(&p.id).copied().unwrap_or(0),
                _ => 0,
            };
            let (woff, ioff) = (off(&t.parents[1]), off(&t.parents[2]));
            eval_cpu_submit(ctx, t.id, share, *tt, *k, *h, &vals, woff, ioff).await?
        }
        Op::CpuShareFinish { share, t: tt, k, h } => {
            // parents[1] = submit；用它做 pending key（也是顺序边）。
            let submit_id = t.parents[1].id;
            eval_cpu_finish(ctx, share, *tt, *k, *h, &vals, submit_id).await?
        }
        // 裸块叶:事实取本节点声明(dtype + 阶数)
        Op::Block { id } => Bytes::new(*id, 0, dtype, shape.len() as u8),
        // 纯元数据视图:透传父块(零拷贝)—— 但**事实面按本节点视图重定形**
        // (否则下游按父块标注发射 ⇒ rank/dtype 错,2026-10-15 事实面门实测)
        Op::Reshape => {
            ctx.track_alias(vals[0].id);
            vals[0].clone().view(dtype, shape.len() as u8)
        }
        // 刀1:连续切片视图(与 Reshape 同族透传;偏移在消费面由节点 op
        // 合成 Arg::BlockSlice,此处块句柄 = 父块全长 —— CSE/回收按块计)
        Op::SliceView { .. } => {
            ctx.track_alias(vals[0].id);
            vals[0].clone().view(dtype, shape.len() as u8)
        }
        Op::MatmulNtFp8 { gelu, alpha } => {
            // parents = [qx(e4m3), qw(e4m3), bias(f16)]；shape = [tokens, feats]
            let (m_tok, n_feat) = (shape[0], shape[1]);
            let k = t.parents[0].shape.last().copied().unwrap_or(0);
            if dtype != Dtype::F16 {
                return Err(ModelError::Msg(format!(
                    "matmul_nt_fp8: 只出 F16（cuBLASLt fp8→f16），得 {dtype:?}"
                )));
            }
            let out = ctx
                .alloc_out(dtype, m_tok * n_feat, false, class)
                .await?
                .view(dtype, shape.len() as u8);
            owl_shared::slab_hint::probe_name(out.id, class);
            ctx.track_new(out.id);
            let msg = crate::ops::lower_gemm_fp8(&ins, &out, n_feat, k, m_tok, *alpha, *gelu);
            ctx.emit_launch(msg).await?;
            law_check(ctx, "gemm_fp8", &out, m_tok * n_feat, dtype, None, &[]).await?;
            out
        }
        Op::Matmul | Op::MatmulNt | Op::MatmulNtBias { .. } => {
            let (m, n) = (shape[0], shape[1]);
            let (with_bias, bias_gelu) = match t.op {
                Op::MatmulNtBias { gelu } => (true, gelu),
                _ => (false, false),
            };
            if with_bias && t.parents.len() != 3 {
                return Err(ModelError::Msg(format!(
                    "matmul_nt_bias: parents {} ≠ 3（x/w/bias）",
                    t.parents.len()
                )));
            }
            // k = 内维 = x 声明 shape 末维(C1:只读声明 shape;原取 ins[0].len
            // 在多行 [m,k] 时越界读 —— 此 bug 被"历届测试都单行"掩盖)
            // k = 内维 = x 声明 shape 末维(C1:只读声明 shape;原取 ins[0].len
            // 在多行 [m,k] 时越界读 —— 此 bug 被"历届测试都单行"掩盖)。
            // 空形状此处**不可达**(2026-10-17 审查 §六轮定判)两点:
            // ①`TensorOps::matmul/matmul_nt` 声明面已按 rank ≥ 1 律毒化;
            // ②本函数在执行本臂前先经父值求值,父节点带毒 ⇒ 更早以
            // "[毒值落地]" 返回 Err(见上方 `t.err` 门)。故 `unwrap_or(0)` 只是
            // 形式默认,不会把 0 送进几何。
            let k = t.parents[0].shape.last().copied().unwrap_or(0);
            let out = ctx
                .alloc_out(dtype, m * n, false, class)
                .await?
                .view(dtype, shape.len() as u8);
            owl_shared::slab_hint::probe_name(out.id, class);
            ctx.track_new(out.id);
            if dtype == Dtype::F16 || dtype == Dtype::BF16 {
                // f16/bf16:foreign-kernel 通道(cuBLAS;nt = owl Linear 惯例)。
                // gemm 侧 cm 约定:m = n_out(权重行)/ n = T(2026-09-26 修正:
                // 原误传 (m=T, n=n_out),T=1 即 B 操作数越界读 → ILLEGAL_ADDRESS)
                // bf16 臂(E5-DF3 同日十四;DFlash2 草稿非量化投影)
                let nt = matches!(t.op, Op::MatmulNt | Op::MatmulNtBias { .. });
                let msg = if with_bias {
                    if dtype != Dtype::F16 {
                        return Err(ModelError::Msg(format!(
                            "matmul_nt_bias: 只接 F16（cuBLASLt bias epilogue），得 {dtype:?}"
                        )));
                    }
                    crate::ops::lower_gemm_bias(&ins, &out, n, k, m, nt, bias_gelu)
                } else {
                    crate::ops::lower_gemm(&ins, &out, n, k, m, nt, dtype == Dtype::BF16)
                };
                ctx.emit_launch(msg).await?;
                law_check(ctx, "gemm", &out, m * n, dtype, None, &[]).await?;
            } else {
                if with_bias {
                    return Err(ModelError::Msg(
                        "matmul_nt_bias: 非 F16 无 native 臂（仅 cuBLASLt 通道）".into(),
                    ));
                }
                let msg = if matches!(t.op, Op::MatmulNt) {
                    crate::ops::lower_matmul_nt(&ins, &out, m, k, n)
                } else {
                    crate::ops::lower_matmul(&ins, &out, m, k, n)
                };
                ctx.emit_launch(msg).await?;
            }
            out
        }
        Op::Call { op, aux } | Op::CallDst { op, aux } => {
            // **CallDst**:parents[0] = dest(写入既有块;不新分配)。余下父 = 核输入。
            let dst_in = if matches!(t.op, Op::CallDst { .. }) {
                Some(vals[0].clone())
            } else {
                None
            };
            let is_dst = dst_in.is_some();
            let slot_ins: &[crate::contract::Arg] = if dst_in.is_some() {
                &ins[1..]
            } else {
                &ins[..]
            };
            // 性能面:宿主链分段(选核 / 构件 / 分配 / 线格式构造 / 发射)
            let mut lap = if perf.host() {
                Some(LapTimer::start())
            } else {
                None
            };
            // 硬件感知拾取(被动律):环境必传 —— hw 自 face(引擎感知),
            // page 自页策略单源;kernels/解释器零探测。CPU face 无环境 =
            // 结构化"需 GPU server"(与 Kernel 节点 CPU 口径同)。
            // 环境必传(被动律);face 无环境(CPU face,测试域)= Sm86
            // 占位 —— 纯语义臂(add/mul/silu/sigmoid/rmsnorm)不消费 env,
            // 硬件感知臂在 CPU face 上本就不可达(launch 面结构化拒)
            let mut env = ctx.face.op_env().unwrap_or(owl_kernels::driver::OpEnv {
                hw: owl_kernels::driver::Hw {
                    arch: owl_kernels::Arch::Sm86,
                },
                page: 0,
                head_dim: 0,
                grp: 0,
            });
            env.page = crate::module::kv_paged_policy(dtype)
                .map(|p| p.page)
                .unwrap_or(0);
            // 几何事实自 env 单源补齐(与页同律:解释器 = env 注入点)
            env.head_dim = ctx.env.kv.head_dim;
            env.grp = ctx.env.kv.grp;
            let skip = if dst_in.is_some() { 1 } else { 0 };
            let shapes: Vec<Vec<usize>> = t
                .parents
                .iter()
                .skip(skip)
                .map(|p| p.shape.clone())
                .collect();
            let scalars: Vec<i64> = t
                .args
                .iter()
                .filter_map(|a| match a {
                    crate::ops::KernelArg::Bits(v) => Some(*v as i64),
                    crate::ops::KernelArg::I32(v) => Some(*v as i64),
                    _ => None,
                })
                .collect();
            let pick = owl_kernels::driver::resolve(owl_kernels::driver::OpReq {
                op: op.op_id(),
                env: &env,
                dt: crate::ops::ddt(dtype)?,
                shapes: &shapes,
                aux,
                scalars: &scalars,
            });
            if let Some(l) = lap.as_mut() {
                l.lap("interp.host.seg.resolve");
            }
            class = pick.name; // 类名 = 核名(报告里与图材料单同词表)
                               // **几何取证**(2026-11-25)：`gdn.conv_fwd` 的 grid.z 必须 == batch。
                               // 病理：`driver::gdn::conv_fwd` 用 `req.scalars.first().unwrap_or(1)` 取
                               // batch —— 一旦 scalars 缺失就**静默 `gz=1`**（只有 seq 0 跑，第二序列
                               // 的输出留成 slab 垃圾/NaN）。这里把它变成响亮证据（每进程只喊一次）。
            if op.op_id().0 == "gdn.conv_fwd" {
                use std::sync::atomic::{AtomicBool, Ordering};
                static ONCE1: AtomicBool = AtomicBool::new(false);
                static ONCE2: AtomicBool = AtomicBool::new(false);
                let want_batch = scalars.first().copied().unwrap_or(-1);
                let gz = pick.shape.grid.2 as i64;
                let first_seen = if want_batch >= 2 {
                    !ONCE2.swap(true, Ordering::Relaxed)
                } else {
                    !ONCE1.swap(true, Ordering::Relaxed)
                };
                if first_seen || gz != want_batch {
                    owl_shared::log_info!(
                        "conv-geom",
                        "gdn.conv_fwd rows={:?} scalars={:?} grid={:?} (batch_from_scalar={want_batch}, gz={gz})",
                        shapes.first().map(|s| s.first().copied()),
                        scalars,
                        pick.shape.grid
                    );
                    if gz != want_batch {
                        owl_shared::log_error!(
                            "conv-geom",
                            "gdn.conv_fwd grid.z={gz} != batch={want_batch} —— 第二序列不会被执行(scalars 缺失?)"
                        );
                    }
                }
            }
            let pick_geom = (
                pick.shape.grid.0 as usize,
                pick.shape.grid.1 as usize,
                pick.shape.block.1 as usize,
            );
            if ctx.env.diag.resolve_trace {
                owl_shared::log_debug!(
                    "interp-call",
                    "{:?} -> {} grid={:?} block={:?} smem={} n_elems={}",
                    op,
                    pick.name,
                    pick.shape.grid,
                    pick.shape.block,
                    pick.shape.smem,
                    n_elems
                );
            }
            // 统一构造(2026-10-13 P3 算子准入):
            // ① 已建表算子(meta 在场)⇒ 名字/源码/槽序全取算子元数据,
            //    foreign 家族臂的 SOURCE 为空 ⇒ server 走家族 FFI;
            // ② 未建表 foreign 臂 ⇒ 家族线契约 sig(face 单源);
            // ③ 未建表 native ⇒ 登记表(仅引入)
            let kernel = if pick.meta().is_some() {
                crate::kernel::with_pick(pick)
            } else {
                match crate::ops::foreign_sig(pick.name) {
                    Some(sig) => crate::kernel::Kernel::new(pick.name, "").with_sig(sig),
                    None => crate::kernel::with_pick(pick),
                }
            };
            // 以下 = 统一发射面(登记表 dtype 守门 + alloc + lower + launch)
            // dtype 守门(F 轮):口径 = **算子声明的输出槽 dtype**(原登记表
            // `Entry.dtype` 的等价物,已从声明面派生)
            if let Some(od) = crate::kernel::lookup(kernel.name).and_then(|m| m.out_dtype()) {
                if od != dtype {
                    return Err(ModelError::Msg(format!(
                        "[dtype 守门] kernel \"{}\" 声明输出为 {:?},实得 {:?}\n{}",
                        kernel.name,
                        od,
                        dtype,
                        std::backtrace::Backtrace::force_capture()
                    )));
                }
            }
            if let Some(l) = lap.as_mut() {
                l.lap("interp.host.seg.build");
            }
            let out = match dst_in {
                // dest = 既有块(同块别名;不分配、不 memset)
                Some(b) => {
                    ctx.track_alias(b.id);
                    b
                }
                None => ctx
                    .alloc_out(dtype, n_elems, law_zero_for(class), class)
                    .await?
                    .view(dtype, shape.len() as u8),
            };
            // 峰值归因:本输出块挂上核名(`class` 已在上面 resolve 处覆写为核名)
            owl_shared::slab_hint::probe_name(out.id, class);
            if let Some(l) = lap.as_mut() {
                l.lap("interp.host.seg.alloc");
            }
            // dest 复用既有块 ⇒ **不**新记一次(否则同一块被当两个 node 记账,
            // live 账虚高、槽位判断误伤;实测 27B 触发 `live-dup` 与池耗尽)
            if !is_dst {
                ctx.track_new(out.id);
            }
            let msg = crate::ops::lower_kernel(&kernel, &t.args, slot_ins, &out, n_elems);
            if let Some(l) = lap.as_mut() {
                l.lap("interp.host.seg.lower");
            }
            ctx.emit_launch(msg).await?;
            // **单步 NaN 扫描**（`OWL_NAN_OP=<核名子串>`；2026-12-16 NaN 案）。
            //
            // 「逐步调试」口径：命中子串的核**发射后立刻排水**，把输出块与各父块
            // 都读回来数非有限 —— 因此能把「第一个产出 NaN 的那一发」点名，
            // 并分出是 **输出** 坏（核自己写坏）还是 **输入** 坏（上游脏）。
            // 生产恒关；`[nan-op]` 一行为一次命中（含命中序号，用于定位第几层）。
            if nan_op_hit(class) {
                nan_op_scan(
                    ctx,
                    class,
                    &out,
                    dtype,
                    n_elems,
                    &shape,
                    &parent_blocks_pre(&vals, t),
                    &t.parents.iter().map(|p| parent_op_kind(p)).collect::<Vec<_>>(),
                    &t.parents.iter().map(|p| p.shape.clone()).collect::<Vec<_>>(),
                    &t.parents.iter().map(|p| p.id).collect::<Vec<_>>(),
                    &t.parents.iter().map(|p| leaf_id(p)).collect::<Vec<_>>(),
                    slot_ins,
                )
                .await?;
            }
            let parent_blocks: Vec<(Bytes, Dtype, usize)> = vals
                .iter()
                .zip(t.parents.iter())
                .map(|(b, p)| (b.clone(), p.dtype, p.shape.iter().product::<usize>()))
                .collect();
            law_check(
                ctx,
                class,
                &out,
                n_elems,
                dtype,
                Some((
                    pick_geom.0,
                    pick_geom.1,
                    pick_geom.2,
                    n_elems,
                    slot_ins.len(),
                )),
                &parent_blocks,
            )
            .await?;
            if let Some(l) = lap.as_mut() {
                l.lap("interp.host.seg.launch");
            }
            out
        }
        // ★ **发射路由切换**(2026-12-06 刀 B):零计算、零分配;值 = 父块别名。
        // 池化口径下与 launch 同批入队(`queue` 保序 ⇒ 换流点在批里也精确);
        // 未池化 = 一条 `exec` 往返(与 `launch` 同档)。
        Op::Route { sid } => {
            ctx.emit_route(*sid).await?;
            // 两父:`[0]` = 顺序锚(可指向支流命令),`[1]` = 值透传;单父时两者同块。
            ctx.track_alias(vals[1].id);
            vals[1].clone()
        }
        // ★ **合流**(刀 B):`vals[0]` 只为发射顺序而求值(支链尾部),
        // 值面透传 `vals[1]`。
        Op::Join => {
            ctx.emit_join().await?;
            ctx.track_alias(vals[1].id);
            vals[1].clone()
        }
        Op::SlotWrite => {
            ctx.track_alias(vals[0].id);
            vals[0].clone()
        }
        #[allow(unreachable_patterns)] // 防御臂:Op 新增变体时给运行时错值而非静默
        other => return Err(ModelError::Msg(format!("eval 未覆盖: {other:?}"))),
    };
    // ★ **S4 ③':TP 行并行 ⇒ 解释器统一追加 allreduce**(层只给标记;
    //   用户裁决 2026-10-17:感知下沉到解释器层)。
    //   标记来源 = 节点上的 `tp_role`(`Linear::new` 从规则表算好透传);
    //   语义 = payload 原地累加(输出仍是 `out` 的同块别名)。
    let out: Bytes = if t.tp_role == crate::plan::rules::WeightRule::UniformRow {
        // 2026-10-27:1-stage 对称 arena 已从配置面退役(实测中性)⇒ AR 恒走
        // stage+reduce 两段 / fused / ar2 三档。
        {
            match ctx.tp.as_ref() {
                Some(tp) => {
                    if n_bytes as u64 > tp.slot_bytes {
                        return Err(ModelError::Msg(format!(
                        "TP allreduce: 载荷 {n_bytes}B > slot {}B(v1 单块;多块是 S5 ——                          调大 staging 或改计划)",
                        tp.slot_bytes
                    )));
                    }
                    // ★ **rank 标记点(K1;用户裁决"注入点打标")** —— 层键不在
                    //   节点上(layer 零改动的代价),故标记 = 静态 tag 计数(per
                    //   rank;store 缺席 = 静默跳过,纯观测面)+ debug 日志(节点
                    //   id/label/字节数;log 未开 = 编译期零成本)。
                    //   位置 = 决策点(发射之前):即便发射失败,标记也如实记下
                    //   "此处该 AR"(观测与执行解耦)。
                    let rank = tp.plan.rank();
                    let tag = match rank {
                        0 => "tp.ar.r0",
                        1 => "tp.ar.r1",
                        _ => "tp.ar.rN",
                    };
                    owl_shared::metrics::with_metrics_store(|s| {
                        s.counter_add(tag, 1, file!(), line!())
                    });
                    owl_shared::log_debug!(
                    "tp",
                    "AR 注入 rank={rank} node={} op={:?} tp_role={:?} label={:?} bytes={n_bytes} slot={}",
                    t.id(),
                    t.op,
                    t.tp_role,
                    t.label(),
                    tp.slot_bytes
                );
                    // ★ **1-stage(§35)**:本次输出落在对称槽里 ⇒ 融合核**原地加对端槽**
                    // (没有 stage 段、没有拷贝、少一个图节点)。判据 = `out.id` 是不是
                    // arena 的槽(alloc 时选的那一个)—— 不需额外字段/标志。
                    // ★ **路径存在性判据**(2026-10-18):`tp.ar.1stage` / `tp.ar.v1`
                    // 两个 counter —— 门断言"开 1-stage 时前者 > 0 且后者 == 0"。
                    // 动机是现场教训:融合核写好了、门全绿,但它**一次都没被走到**
                    // (只改了 `Op::Call` 的 alloc,payload 却来自 `Op::Matmul`)。
                    // ★ **push 档(§36.6/§36.7)**:两核把 `own`/`peer` **实参对调** ——
                    //   v1 : stage 写**本端**槽 → reduce 读**对端**槽（数据腿 = 读对端）
                    //   push: stage 写**对端**槽 → reduce 读**本端**槽（数据腿 = 写对端）
                    // 协议（credit / produced / rendezvous / 两级等待）**逐字不变** ——
                    // 两个游标的相对比较在两种绑法下都成立（推导见 §36.6）。
                    // ★ **push 档(§36.6/§36.7)**:header(`own`/`peer`)两档**都不变**;
                    // 变的只是**数据块** —— stage 写哪里 / reduce 读哪里。
                    //   v1 : stage 写**本端**槽 → reduce 读**对端**槽(数据腿 = 读对端)
                    //   push: stage 写**对端**槽 → reduce 读**本端**槽(数据腿 = 写对端)
                    // 为什么 header 不动:`wait_done`/`blocks_done` 是**本核内部的块间
                    // 令牌** —— 把它们搬到对端会让 15 个 block 紧自旋**远端读**,实测把
                    // AR 从 601µs 拉到 1225µs(§36.8)。协议(credit/produced/rendezvous)
                    // 在两种绑法下都成立(推导见 §36.6)。
                    // 数据块:v1 = stage 写本端槽 → reduce 读对端槽;
                    // host CE-push = stage 写**对端** host 槽 → reduce 读**本端**
                    // host 槽(消费者读本地 pinned 内存,避免对端 GPU 直接读
                    // 另一张卡 CE 写出的 host 段 —— 2026-11-04 的可见性坑)。
                    let host_push = tp.host_own != 0;
                    let (stage_data, reduce_data) = if host_push {
                        (tp.peer.clone(), tp.own.clone())
                    } else {
                        (tp.own.clone(), tp.peer.clone())
                    };
                    // host CE stage:payload 先由 copy engine D2H 到对端 host
                    // 槽(13 GB/s 级),随后 stage 核只用 16B 幂等写发布 produced。
                    // 单槽布局(host handshake 强制 slots=1)⇒ slot 偏移固定 64。
                    //
                    // fp8 档(host_f8):先在本端 device scratch 上量化(现役
                    // stage f8 核 + dummy header),再 CE 搬约 0.515× 的紧凑
                    // 载荷;reduce 读本地 host 并反量化。这样 CE 与 host 读都
                    // 减半,且不改变真实 produced/consumed 的发布序。
                    // host 小包快路:barrier-only 单核,写 peer host / 读 own host。
                    // CE 的 CopyBlock + stage signal + reduce 三节点对 10KB 级
                    // decode 是节点税主导;barrier 核只有一次发射/一次往返。
                    // 它使用 header +48/+56 的独立 32-bit 游标,与 prefill f8 的
                    // v1 produced/consumed(+0/+8)互不干扰。
                    let host_barrier = host_push && n_bytes <= TP_HOST_BARRIER_MAX_BYTES;
                    if host_barrier {
                        owl_shared::metrics::with_metrics_store(|s| {
                            s.counter_add("tp.ar.host_barrier", 1, file!(), line!())
                        });
                        let call = owl_kernels::client::comm::ArFusedCall::new(
                            out.clone(),
                            tp.own.clone(),
                            tp.peer.clone(),
                            tp.peer.clone(), // data_w: 写对端 host
                            tp.own.clone(),  // data_r: 读本端 host
                            n_bytes as u64,
                            tp.slot_bytes,
                            0,
                        )
                        .with_barrier(true)
                        .to_launch();
                        emit_launch_pooled(ctx.face, ctx.pool.is_some(), call).await?;
                        return Ok(out);
                    }
                    let host_f8 = host_push
                        && tp.ar_f8
                        && n_bytes >= 262_144
                        && matches!(dtype, Dtype::F16 | Dtype::BF16);
                    let (stage_local, copy_len) = if host_push {
                        owl_shared::metrics::with_metrics_store(|s| {
                            s.counter_add("tp.ar.host_push", 1, file!(), line!())
                        });
                        if host_f8 {
                            owl_shared::metrics::with_metrics_store(|s| {
                                s.counter_add("tp.ar.host_f8", 1, file!(), line!())
                            });
                            let q = tp.host_quant.as_ref().ok_or_else(|| {
                                ModelError::Msg(
                                    "host CE fp8: TpCtx 缺 host_quant scratch(装配路径错)".into(),
                                )
                            })?;
                            let d = tp.host_dummy.as_ref().ok_or_else(|| {
                                ModelError::Msg(
                                    "host CE fp8: TpCtx 缺 host_dummy header(装配路径错)".into(),
                                )
                            })?;
                            // 只量化到 device;dummy header 与真实协议隔离。
                            let quant = owl_kernels::client::comm::ArStageCall::new(
                                out.clone(),
                                d.clone(),
                                d.clone(),
                                q.clone(),
                                n_bytes as u64,
                                0,
                                0,
                            )
                            .with_f8(true)
                            .to_launch();
                            emit_launch_pooled(ctx.face, ctx.pool.is_some(), quant).await?;
                            // signal 核按 payload dtype 选实例;q 本身是 U8 raw,
                            // 只借用其字节视图(16B 幂等写)。
                            (
                                q.clone().view(dtype, 1),
                                host_f8_compact_bytes(n_bytes, dtype)?,
                            )
                        } else {
                            (out.clone(), n_bytes)
                        }
                    } else {
                        (out.clone(), n_bytes)
                    };
                    if host_push {
                        // raw 档 src 是 payload 块(偏移 0);f8 档 src 是
                        // 带 64B 头前缀的 device scratch(数据从 64 起)。
                        let src_off = if host_f8 {
                            owl_kernels::family::comm::asset::AR_HDR_BYTES as usize
                        } else {
                            0
                        };
                        let copy = DevCommand::CopyBlock {
                            src: stage_local.id,
                            src_off_bytes: src_off,
                            dst: tp.peer.id,
                            dst_off_bytes: owl_kernels::family::comm::asset::AR_HDR_BYTES as usize,
                            len_bytes: copy_len,
                        };
                        if ctx.pool.is_some() {
                            // 与前后 Launch 同批提交(不能在 AR 热路径 flush)。
                            let _ = ctx.face.queue(copy)?;
                        } else {
                            ctx.face.exec(copy).await?.into_done("tp.host.stage_copy")?;
                        }
                    }
                    // **融合档**(§11.2;缺省关 —— 配置显式开):一核做完两段。
                    // 只非 fp8 载荷(fp8 腿仍两核 —— 阈值与 `ar_f8` 同源)。
                    // **AR-2 窗口按相位取**(见常量注):decode/spec 覆盖宽 4 的
                    // verify(320KiB),prefill 维持旧口径(不动预填数值面)。
                    let decode_like = matches!(
                        ctx.env.phase,
                        crate::env::EvalPhase::Decode | crate::env::EvalPhase::Spec
                    );
                    let ar2_cap = if decode_like {
                        TP_AR2_MAX_BYTES_DECODE
                    } else {
                        TP_AR2_MAX_BYTES
                    };
                    // fp8 腿的门与 ar2 上限**同源**(2026-11-27):两个各自的硬编码
                    // 262_144 会让「宽 4 的 decode verify(320KiB)」永远先被 f8 吃掉。
                    let f8_leg = tp.ar_f8 && n_bytes > ar2_cap;
                    // **AR-2(2026-10-23)**:小包 graph 专用 barrier-only。
                    // 10KB decode 实测 SGLang 一阶段 9.3µs vs owl fused+push 26.3µs;
                    // 目标 = 去掉 produced/consumed 信用/尾部 rendezvous/全线程 fence。
                    let ar2_leg = tp.ar2 && !f8_leg && n_bytes <= ar2_cap;
                    if ar2_leg {
                        owl_shared::metrics::with_metrics_store(|s| {
                            s.counter_add("tp.ar.ar2", 1, file!(), line!())
                        });
                        // AR-2 数据腿：缺省 pull（写本端、读对端）；
                        // `ar2_push` = 写对端、读本端（P2P store，两卡同时向对方发）。
                        let (data_w, data_r) = if tp.ar2_push {
                            (tp.peer.clone(), tp.own.clone())
                        } else {
                            (tp.own.clone(), tp.peer.clone())
                        };
                        let call = owl_kernels::client::comm::ArFusedCall::new(
                            out.clone(),
                            tp.own.clone(),
                            tp.peer.clone(),
                            data_w,
                            data_r,
                            n_bytes as u64,
                            tp.slot_bytes,
                            0,
                        )
                        .with_barrier(true)
                        .to_launch();
                        emit_launch_pooled(ctx.face, ctx.pool.is_some(), call).await?;
                        return Ok(out);
                    }
                    if tp.ar_fused && !f8_leg {
                        owl_shared::metrics::with_metrics_store(|s| {
                            s.counter_add("tp.ar.fused", 1, file!(), line!())
                        });
                        // stage 的 data 槽 = **写目标**;reduce 的 data 槽 = **读源**
                        let fused = owl_kernels::client::comm::ArFusedCall::new(
                            out.clone(),
                            tp.own.clone(),
                            tp.peer.clone(),
                            stage_data,
                            reduce_data,
                            n_bytes as u64,
                            tp.slot_bytes,
                            0,
                        )
                        .to_launch();
                        emit_launch_pooled(ctx.face, ctx.pool.is_some(), fused).await?;
                        return Ok(out);
                    }
                    // **两核档的路径判据**(融合档已在上分支 return ⇒ 到这里必是两核)
                    owl_shared::metrics::with_metrics_store(|s| {
                        s.counter_add("tp.ar.v1", 1, file!(), line!());
                        // 取证(2026-11-27):v1 大包的**尺寸分布**(64KiB 分档 + dtype)
                        // —— CUPTI 账显示 1024 发 stage ≈500KB/发,但 `tp_vocab_split`
                        // 开关不影响它 ⇒ 必须按尺寸把「谁在发」钉出来。
                        let kb = (n_bytes as u64).div_ceil(64 * 1024);
                        s.counter_add(
                            &format!("tp.ar.v1.kb{kb}.{:?}.{:?}", dtype, ctx.env.phase),
                            1,
                            file!(),
                            line!(),
                        );
                    });
                    // 两段(私有 payload ⇒ 先 stage 到 staging,再归约对端/本端 slot)。
                    // host CE-push 的 stage 数据已由 CopyBlock 搬完;这里只发
                    // **幂等 16B 写 + produced 发布**(stage 核的最低输出元素是 1)。
                    let stage_bytes = if host_push {
                        copy_len.min(16) as u64
                    } else {
                        n_bytes as u64
                    };
                    let stage = owl_kernels::client::comm::ArStageCall::new(
                        stage_local.clone(),
                        tp.own.clone(),
                        tp.peer.clone(),
                        stage_data,
                        stage_bytes,
                        tp.slot_bytes,
                        0,
                    )
                    // **载荷分档**(§47 第二步的既定设计):fp8 只对**大载荷**净赚
                    // —— 2026-10-19 实测:prefill(10.5MB/次)+7.3%,而 decode
                    // (10KB/次)量化开销 > 省下的传输(-6.4%)。阈值 256KB 落在两
                    // 者之间(chunk128 ⇒ 1.3MB、decode ⇒ 10KB)。
                    .with_f8(!host_push && tp.ar_f8 && n_bytes >= 262_144)
                    .to_launch();
                    emit_launch_pooled(ctx.face, ctx.pool.is_some(), stage).await?;
                    let reduce = owl_kernels::client::comm::ArReduceCall::new(
                        out.clone(),
                        tp.own.clone(),
                        tp.peer.clone(),
                        reduce_data,
                        n_bytes as u64,
                        tp.slot_bytes,
                        0,
                    )
                    .with_f8(host_f8 || (!host_push && tp.ar_f8 && n_bytes >= 262_144))
                    .to_launch();
                    emit_launch_pooled(ctx.face, ctx.pool.is_some(), reduce).await?;
                    out // 别名:payload 原地累加(v1/push 两段路径:原地加在 payload 上)
                }
                None => out, // 单卡:无 TP 上下文
            }
        }
    } else {
        out
    };
    ctx.memo_put(t.id, out.clone());
    // ── 性能面:本节点账落地(排他宿主时;tag = interp.host.node.<phase>.<class>)──
    if let Some(t0) = t_node {
        perf_rec(
            &format!("interp.host.node.{}.{}", perf.phase, class),
            t0.elapsed(),
        );
    }
    // ── 活性中途回收(2026-10-02;scoped 独占;在 Tap 窗口后 —— 观测窗
    // 律要求父输入窗口内存活)── 逐父递减剩余消费者数;计零 = 节点死亡
    // → memo 摘除 + 块归属减一;归零且竞技场原生且非本节点输出(透传
    // 别名防误焚)→ 立即 free。流序安全:消费 kernel 已入队,free 同流
    // 排在其后;根带 +1 永不中途回收。
    if ctx.reclaim {
        for (p, b) in t.parents.iter().zip(vals.iter()) {
            let cnt = ctx.pending.entry(p.id).or_insert(0);
            // 注:此处 cnt 尚未减,pending 推送在减完后(见下方;与 users 同点)
            if *cnt > 0 {
                *cnt -= 1;
            }
            if *cnt == 0 {
                ctx.memo.remove(&p.id);
                let bid = b.id;
                if let Some(u) = ctx.block_users.get_mut(&bid) {
                    if *u > 0 {
                        *u -= 1;
                    }
                    let left_u = *u; // ← 取完即放(下面要调 ctx.* ⇒ 不能揣着可变借)
                                     // 引用计数推送(诊断):此刻 users 已减、pending 已减(上面那行)
                    owl_shared::slab_hint::probe_refs(
                        bid,
                        left_u,
                        ctx.pending.get(&bid).copied().unwrap_or(0),
                    );
                    if left_u == 0 {
                        // 回收出口四个判定各记一笔(诊断;见 `slab_hint::live_diag`)
                        use owl_shared::slab_hint::live_diag::{outcome, refuse, Refuse};
                        // **决定点落账**(按名分账:字节/次数/残余 users)——
                        // 尺寸口径 = 视图元素数 × dtype(别名块可能小于底层块,量级够用)
                        let bytes = b.len.saturating_mul(b.dtype.size_bytes());
                        if bid == out.id {
                            refuse(Refuse::Alias);
                            outcome(bid, bytes, Some(Refuse::Alias), left_u);
                        } else if !ctx.arena_set.contains(&bid) {
                            refuse(Refuse::NotArena);
                            outcome(bid, bytes, Some(Refuse::NotArena), left_u);
                        } else {
                            outcome(bid, bytes, None, 0);
                            ctx.arena_set.remove(&bid);
                            // **释放后摘掉块计数**(2026-10-20):`block_users` 按**块**计、
                            // 回收按**父边**递减 ⇒ 同一块被两个节点当父用(残差流常态)时
                            // 计数先到 0,再来一条父边就会**二次 free**。
                            // 不改变计数口径(那会牵动 liveness 四门),只把"已还"的块
                            // 从表里摘掉 ⇒ 第二条父边落到 `NotTracked`(不计账、不还)。
                            ctx.block_users.remove(&bid);
                            ctx.release_block(bid).await?;
                        }
                    } else {
                        owl_shared::slab_hint::live_diag::refuse(
                            owl_shared::slab_hint::live_diag::Refuse::Users,
                        );
                        // 决定点被 users 拦下:落账(残余 users 一并记下)
                        let bytes = b.len.saturating_mul(b.dtype.size_bytes());
                        owl_shared::slab_hint::live_diag::outcome(
                            bid,
                            bytes,
                            Some(owl_shared::slab_hint::live_diag::Refuse::Users),
                            left_u,
                        );
                    }
                } else {
                    owl_shared::slab_hint::live_diag::refuse(
                        owl_shared::slab_hint::live_diag::Refuse::NotTracked,
                    );
                }
            } else {
                owl_shared::slab_hint::live_diag::refuse(
                    owl_shared::slab_hint::live_diag::Refuse::Pending,
                );
            }
        }
    }
    // ── Tap:After 窗口(输出已入 memo;父输入仍在 memo 存活)──
    // 观测窗口律:数据读取由解释器代执行并在窗口内完成;窗口外读块
    // 未定义(scratch 块 eval 结束后可被池复用)。tap 无 launch/alloc
    // 权 —— 观测在结构上不可能改变计算(对照 harvest 重放污染)。
    // f16 基线(F5):观测读回按块 dtype 解码(f32 硬解码会读歪 rms)
    // 观测窗口要读设备数据(dtoh = 单条命令)⇒ **先提交累积批**(保序)。
    // tap 未武装是生产常态 ⇒ 这里零开销(一个 Option 判空)。
    if ctx.tap.is_some() {
        ctx.flush_batch().await?;
    }
    if let Some(tap) = ctx.tap.as_deref_mut() {
        let ev = NodeEvent {
            id: t.id,
            op: &t.op,
            dtype,
            shape: &t.shape,
            depth: t.depth,
            tag: t.label.as_deref(),
            out: BlockRef {
                block_id: out.id,
                len: out.len,
            },
        };
        match tap.on_node(&ev) {
            Want::Quiet | Want::Keep => {} // Keep:MVP 未实施,按 Quiet 落空
            Want::Stats => {
                let mut buf = vec![0u8; n_bytes];
                ctx.face.dtoh(&out, &mut buf).await?;
                let host = decode_host(dtype, &buf);
                tap.on_stats(t.id, BlockStats::of(&host));
            }
            Want::Bytes => {
                let mut buf = vec![0u8; n_bytes];
                ctx.face.dtoh(&out, &mut buf).await?;
                let host = decode_host(dtype, &buf);
                tap.on_bytes(&ev, &host);
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tp_injection_tests {
    //! **S4 ⑤-K1 注入口门**:解释器尾部按 `ctx.tp` 注入 allreduce ——
    //! ① 单卡(`tp = None`)零注入(求值照常成功);
    //! ② `tp = Some` ⇒ 真走到 comm 发射(CpuFace 无该核 ⇒ 响亮拒,
    //!    错误文本必须点名 **stage 核** —— 证明注入口生效且顺序不是乱发);
    //! ③ 标记:per-rank 计数进 metrics(决策点打标;静态 tag)。
    use super::*;
    use crate::contract::DeviceClient as _;
    use crate::plan::rules::WeightRule;
    use crate::plan::tp::TpPlan;
    use crate::tensor::TensorOps;

    fn row_node() -> TensorOps {
        TensorOps::zeros(Dtype::F32, vec![1, 2]).with_tp_role(WeightRule::UniformRow)
    }

    /// 单卡:tap 未开、无 TP 上下文 ⇒ 零发射(历史行为不变)
    #[tokio::test]
    async fn no_tp_means_no_injection() {
        let mut face = owl_cpu::CpuFace::new();
        let r = eval_ops_scoped_env(
            &row_node(),
            &mut face,
            crate::env::EnvProvider::default(),
            None,
        )
        .await;
        assert!(r.is_ok(), "tp = None 不应触发任何 comm 发射:{:?}", r.err());
    }

    /// TP:注入 stage→reduce;CpuFace 在 stage 核上响亮拒(且名字可断言)
    #[tokio::test]
    async fn tp_injects_ar_and_marks_rank() {
        let _ = owl_shared::metrics::init_metrics(owl_shared::metrics::MetricsStore::new());
        let mut face = owl_cpu::CpuFace::new();
        let own = face
            .alloc(Dtype::F32, 16, "tp.own")
            .await
            .expect("own staging 块(64B)");
        let peer = face
            .alloc(Dtype::F32, 16, "tp.peer")
            .await
            .expect("peer staging 块(64B)");
        let tp = crate::module::TpCtx {
            plan: TpPlan::new(1, 2).expect("rank 1/2"),
            own,
            peer,
            slot_bytes: 64,
            ar_f8: false,    // 测试档:载荷走 f16(装配期由配置填)
            ar_fused: false, // 测试档:两核路(融合档由配置开)
            ar2: false,      // 测试档:不走 barrier-only
            ar2_push: false, // 测试档:pull
            host_own: 0,     // 测试档:P2P
            host_quant: None,
            host_dummy: None,
        };
        let err = eval_ops_scoped_env(
            &row_node(),
            &mut face,
            crate::env::EnvProvider::default(),
            Some(&tp),
        )
        .await
        .expect_err("tp = Some 必须走到 comm 发射(CpuFace 无此核 ⇒ 响亮拒)");
        let msg = format!("{err}");
        assert!(
            msg.contains("owl_comm_ar_stage"),
            "注入的应是 stage 核(顺序：stage → reduce);实得: {msg}"
        );
        // 标记面:rank=1 的静态 tag 计数 ≥ 1(注入口在决策点打标)
        let hits: u64 = owl_shared::metrics::query_metrics(
            &owl_shared::metrics::MetricsFilter::new().tag("tp.ar.r1"),
        )
        .iter()
        .map(|r| r.counter)
        .sum();
        assert!(hits >= 1, "rank 标记缺失(metrics tp.ar.r1;实得 {hits})");
    }

    /// **载荷超 slot ⇒ 响亮拒**(v1 单块;多块留给 S5)
    #[tokio::test]
    async fn payload_over_slot_is_loud() {
        let mut face = owl_cpu::CpuFace::new();
        let own = face.alloc(Dtype::F32, 4, "tp.own").await.expect("own(16B)");
        let peer = face
            .alloc(Dtype::F32, 4, "tp.peer")
            .await
            .expect("peer(16B)");
        let tp = crate::module::TpCtx {
            plan: TpPlan::new(0, 2).expect("rank 0/2"),
            own,
            peer,
            slot_bytes: 4,   // < 载荷 8B
            ar_f8: false,    // 测试档:载荷走 f16(装配期由配置填)
            ar_fused: false, // 测试档:两核路(融合档由配置开)
            ar2: false,      // 测试档:不走 barrier-only
            ar2_push: false, // 测试档:pull
            host_own: 0,     // 测试档:P2P
            host_quant: None,
            host_dummy: None,
        };
        let err = eval_ops_scoped_env(
            &row_node(),
            &mut face,
            crate::env::EnvProvider::default(),
            Some(&tp),
        )
        .await
        .expect_err("超 slot 必须响亮拒");
        assert!(
            format!("{err}").contains("TP allreduce"),
            "拒收消息须点名 TP allreduce;实得: {err}"
        );
    }
}

#[cfg(test)]
mod liveness_tests {
    use super::*;
    use crate::contract::DeviceClient as _;
    use crate::tensor::TensorOps;
    use crate::testkit::f32b;

    /// 深链(128 级 Add):活性中途回收 → 中间节点逐个死亡,
    /// scoped 候选表应空(历史行为 = 128 块全落候选);根数据收割
    /// 不受影响(值 = 1+128)。CpuFace::free = 无操作,验的是记账面
    /// (候选裁剪 / 归属归零),GPU 域真 free 由引擎 prefill 链路覆盖。
    #[tokio::test]
    async fn scoped_liveness_chain_reclaimed() {
        let mut face = owl_cpu::CpuFace::new();
        let mut x = TensorOps::from_host(Dtype::F32, vec![1], &f32b(&[1.0]));
        let c = TensorOps::from_host(Dtype::F32, vec![1], &f32b(&[1.0]));
        for _ in 0..128 {
            x = x.add(&c);
        }
        let (root, candidates) = eval_ops_scoped(&x, &mut face).await.expect("scoped eval");
        assert!(
            candidates.is_empty(),
            "中途回收后候选表应为空,得 {} 块",
            candidates.len()
        );
        let mut buf = vec![0u8; 4];
        face.dtoh(&root, &mut buf).await.expect("根 dtoh");
        let v = f32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]);
        assert!((v - 129.0).abs() < 1e-5, "链值应 129.0,得 {v}");
    }

    /// **引用计数推送**(2026-10-16):求值器在改动点把 `(users, pending)` 推给
    /// 探针 —— 这是"它凭什么是活的"数据源。
    ///
    /// 判据用**推送计数器**(`slab_hint::refs_pushed`),不用报告文本:
    /// 报告渲染受日志级别影响,而"推了几次"是机械事实。CPU 面跑不了真块叶
    /// (无块账房 ⇒ DeadBlock),所以这里只验"推了且计数随引用增长";
    /// 真实图路径的端到端断言在 engine 侧(probe 窗口内 `refs_pushed > 0`)。
    /// **多根"根套根"的活性回收**(2026-10-19;设计卷 §8.31 立案):
    /// Q 槽(`eval_root_and_q` 的 `[hidden, q₁..qₙ]`)与 DFlash2/MTP taps 正是这种
    /// 形态 —— **根节点在主根子树里**。旧口径逐根 `count_pending` 相加 ⇒ 共享子树的
    /// 边被数 k 次、执行只减一次 ⇒ `pending` 永不归零 ⇒ 中途一块不还
    /// (峰值 = 全图同摊:实测 27B 单 chunk 2064 MiB)。
    ///
    /// 判据(**紧**):活块按**块尺寸**定标 —— 每节点 16 KiB,回收正常时峰值活跃集
    /// 只有个位数块(≤ `8 × NODE`);旧口径会把内层根那半条链(≈48 块)全吊住。
    /// 过激回收会立刻在值上爆(两根的值都验)。
    #[tokio::test]
    async fn multi_root_nested_liveness_reclaimed() {
        use owl_shared::slab_hint;
        const N: usize = 4096; // 每节点 16 KiB
        const NODE: usize = N * 4;
        const GATE: usize = 8 * NODE; // 峰值活跃集上界(个位数块)
        let mut face = owl_cpu::CpuFace::new();
        let c = TensorOps::from_host(Dtype::F32, vec![N], &f32b(&vec![1.0f32; N]));
        let mut x = TensorOps::from_host(Dtype::F32, vec![N], &f32b(&vec![0.0f32; N]));
        let mut inner = None;
        for i in 0..64 {
            x = x.add(&c);
            if i == 48 {
                inner = Some(x.clone()); // 内层根:深处(在主根子树里)
            }
        }
        let inner = inner.expect("内层根");

        // ① 基线:单根口径(既有中途回收)
        slab_hint::probe_on(true);
        let (r1, cand1) = eval_ops_scoped(&x, &mut face).await.expect("单根 scoped");
        let peak_single = slab_hint::probe_end();
        assert!(cand1.is_empty(), "单根档候选表应为空,得 {}", cand1.len());
        assert!(
            peak_single <= GATE,
            "单根基线峰值 {peak_single}B 就该是个位数块(门 {GATE}B)⇒ 基线本身坏了"
        );

        // ② 被验档:多根嵌套(两根:[主根, 内层根])
        slab_hint::probe_on(true);
        let roots = [&x, &inner];
        let outs =
            eval_ops_multi_scoped_env(&roots, &mut face, crate::env::EnvProvider::default(), None)
                .await
                .expect("多根 scoped");
        let peak_multi = slab_hint::probe_end();
        assert_eq!(outs.len(), 2, "两根本都必须拿到值");

        // 值校验(过激回收 = 读到已还块 ⇒ 立刻错值;`dtoh` 读**整块**)
        let mut buf = vec![0u8; NODE];
        face.dtoh(&r1, &mut buf).await.expect("单根 dtoh");
        let v1 = f32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]);
        assert!((v1 - 64.0).abs() < 1e-4, "单根链值应 64.0,得 {v1}");
        for (i, b) in outs.iter().enumerate() {
            let mut bb = vec![0u8; NODE];
            face.dtoh(b, &mut bb).await.expect("多根 dtoh");
            let v = f32::from_le_bytes([bb[0], bb[1], bb[2], bb[3]]);
            let want = if i == 0 { 64.0 } else { 49.0 };
            assert!((v - want).abs() < 1e-4, "多根根#{i} 值应 {want},得 {v}");
        }

        // ③ 门:多根嵌套**不许**把峰值抬到图宽同阶(旧口径 = 内层根那半条链被吊住)
        assert!(
            peak_multi <= GATE,
            "多根嵌套活性峰值 {peak_multi}B ≈ {} 块(门 {GATE}B)⇒ 共享子树的 pending \
             被重复计数(§8.31);单根基线 {peak_single}B",
            peak_multi / NODE
        );
    }

    #[tokio::test]
    async fn eval_pushes_ref_counts_to_probe() {
        let mut face = owl_cpu::CpuFace::new();
        owl_shared::slab_hint::probe_on(true);
        // 菱形:同一块被三处引用(两条边 + 一次透传别名)
        let x = TensorOps::from_host(Dtype::F32, vec![1], &f32b(&[3.0]));
        let sq = x.mul(&x);
        let r = x.reshape(vec![1]);
        let root = sq.mul(&r);
        // CPU 面执行可能结构化拒(块账房/语义面限制);本测只关心**推送**
        let _ = eval_ops_scoped(&root, &mut face).await;
        let pushed = owl_shared::slab_hint::refs_pushed();
        assert!(pushed > 0, "求值必须推送引用计数(0 次 = 推送面断了)");
        owl_shared::slab_hint::probe_on(false);
        // 关探针后不再推(探针关 = 零动作)
        let before = owl_shared::slab_hint::refs_pushed();
        let _ = eval_ops_scoped(&root, &mut face).await;
        assert_eq!(
            owl_shared::slab_hint::refs_pushed(),
            before,
            "探针关必须零推送"
        );
    }

    /// 菱形 + 透传别名:x 被四方引用(mul 两参 + reshape 透传 + mul 右参)
    /// → 块归属按块计数;候选空且无双重 free(若误焚,host 值读回即花);
    /// 值 = x⁴ = 81(x=3:mul(x,x)=9;reshape 透传;9×3=27… 改:root =
    /// sq.mul(&r) = 9×3 = 27;r 的块 = x 的块(透传),值 3 → 27)。
    #[tokio::test]
    async fn scoped_liveness_diamond_and_alias() {
        let mut face = owl_cpu::CpuFace::new();
        let x = TensorOps::from_host(Dtype::F32, vec![1], &f32b(&[3.0]));
        let sq = x.mul(&x); // x 两次出现
        let r = x.reshape(vec![1]); // 透传别名(与 x 同块)
        let root = sq.mul(&r); // x 第三次出现
        let (root, candidates) = eval_ops_scoped(&root, &mut face)
            .await
            .expect("scoped eval");
        assert!(candidates.is_empty(), "菱形/别名候选表应为空");
        let mut buf = vec![0u8; 4];
        face.dtoh(&root, &mut buf).await.expect("根 dtoh");
        let v = f32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]);
        assert!((v - 27.0).abs() < 1e-5, "应 27.0,得 {v}");
    }

    /// **块池命中 + `Zeros` 补零的确定性见证**(P1″)。
    ///
    /// 构造一个确定性求值序:先释放一个**非零**块,紧接着一个 `Zeros`
    /// 节点取块 ——
    ///   `a = (x·c) + one` ⇒ `x·c` 的输出块在 a 节点结束处被释放(16B,非零);
    ///   `v = a + zeros(4)` ⇒ zeros 节点在 a **之后**求值,best-fit/LIFO 恰好
    ///   取到那个非零块。
    /// 若命中后漏掉 `memset_zero`,zeros 块会带着 18.0 的真值 ⇒ v = 37 而非 19。
    /// (CpuFace 的 `alloc` 恒零化,故「池关」口径 = 金标;两口径逐位对比。)
    #[tokio::test]
    async fn pool_hit_zeroed_node_is_really_zeroed() {
        for budget in [0usize, 1 << 20] {
            let mut face = owl_cpu::CpuFace::new();
            let c = TensorOps::from_host(Dtype::F32, vec![4], &f32b(&[2.0; 4]));
            let one = TensorOps::from_host(Dtype::F32, vec![4], &f32b(&[1.0; 4]));
            let x = TensorOps::from_host(Dtype::F32, vec![4], &f32b(&[9.0; 4]));
            let a = x.mul(&c).add(&one);
            let v = a.add(&TensorOps::zeros(Dtype::F32, vec![4]));
            let (root, cands) = eval_ops_scoped_env_pool(
                &v,
                &mut face,
                crate::env::EnvProvider::default(),
                None,
                budget,
                None,
                None,
            )
            .await
            .expect("scoped eval");
            let mut buf = vec![0u8; 16];
            face.dtoh(&root, &mut buf).await.expect("根 dtoh");
            let got = decode_host(Dtype::F32, &buf);
            for g in &got {
                assert!(
                    (g - 19.0).abs() < 1e-5,
                    "budget={budget}: 期望 19(=9×2+1),得 {got:?}(38 则 = 漏了命中后的 memset)"
                );
            }
            // 池收尾已抽干 ⇒ 候选表不应包含池内块(两口径都不重复交还)
            assert!(
                cands.is_empty(),
                "budget={budget}: 候选表应空,得 {}",
                cands.len()
            );
        }
    }

    /// **逐层同形循环:池开 / 池关两口径逐位一致**(复用不得改值)。
    /// 形状 = prefill 的真实分配形状(每层同形 → 池跨层命中)。
    #[tokio::test]
    async fn pool_reuse_matches_pool_off_bit_exact() {
        let build = || {
            let c = TensorOps::from_host(
                Dtype::F32,
                vec![8],
                &f32b(&(0..8).map(|i| i as f32 * 0.5).collect::<Vec<f32>>()),
            );
            let b = TensorOps::from_host(
                Dtype::F32,
                vec![8],
                &f32b(&(0..8).map(|i| 1.0 + i as f32).collect::<Vec<f32>>()),
            );
            let mut x = TensorOps::from_host(Dtype::F32, vec![8], &f32b(&[1.5; 8]));
            for _ in 0..6 {
                x = x.mul(&c).add(&b);
            }
            x
        };
        let mut f_off = owl_cpu::CpuFace::new();
        let (r_off, _) = eval_ops_scoped_env_pool(
            &build(),
            &mut f_off,
            crate::env::EnvProvider::default(),
            None,
            0,
            None,
            None,
        )
        .await
        .expect("池关");
        let mut off = vec![0u8; 32];
        f_off.dtoh(&r_off, &mut off).await.expect("dtoh off");
        let mut f_on = owl_cpu::CpuFace::new();
        let (r_on, cands_on) = eval_ops_scoped_env_pool(
            &build(),
            &mut f_on,
            crate::env::EnvProvider::default(),
            None,
            1 << 20,
            None,
            None,
        )
        .await
        .expect("池开");
        let mut on = vec![0u8; 32];
        f_on.dtoh(&r_on, &mut on).await.expect("dtoh on");
        assert_eq!(on, off, "池开/池关两口径必须逐位一致");
        assert!(cands_on.is_empty(), "候选表应空(池块已入池、不减 arena)");
    }
}

#[cfg(test)]
mod dtype_guard_tests {
    use super::*;
    use crate::contract::{DeviceClient, Dtype};
    use crate::ops::SemanticKernel;
    use crate::tensor::TensorOps;

    /// CPU 面:f16 语义算子结构化报错(CPU 先不搞,裁决)——不许静默
    #[tokio::test]
    async fn cpu_f16_semantic_unsupported() {
        let mut face = owl_cpu::CpuFace::new();
        // Block 叶子(CPU htod 对 f16 本就拒;守门测的是声明 dtype 对账)
        let a = TensorOps::of_block(901, Dtype::F16, vec![2]);
        let b = TensorOps::of_block(902, Dtype::F16, vec![2]);
        let y = a.add(&b);
        let err = eval_ops(y.step(), &mut face).await.unwrap_err();
        let msg = format!("{err}");
        // CPU 拒绝点随面能力漂移(alloc 拒 / 未注册动作 / DeadBlock /
        // dtype 守门),唯一不变量 = **显式报错,绝不静默错值** —— 这才是
        // 本测试守护的性质
        assert!(
            !(msg.is_empty()),
            "f16 语义算子在 CPU 面必须显式报错,得静默通过: {msg}"
        );
    }

    /// Call 通道的 dtype 错位防护(2026-10-12 瘦身后语义升级):名字由
    /// driver 按声明 dt 单源(f16 → f16 核)—— 错位类错误在源头结构性
    /// 消失;CPU 面不能执行 → 必须结构化拒绝(绝不静默错值)
    #[tokio::test]
    async fn f16_registered_kernel_is_rejected() {
        let mut face = owl_cpu::CpuFace::new();
        let src = TensorOps::of_block(903, Dtype::F16, vec![4]);
        let decl = TensorOps::call(SemanticKernel::Narrow)
            .arg(&src)
            .arg_usize(1)
            .arg_usize(4)
            .arg_usize(0)
            .arg_usize(2)
            .with_shape(Dtype::F16, vec![2]);
        assert!(
            eval_ops(decl.step(), &mut face).await.is_err(),
            "CPU 面执行 f16 narrow 必须显式报错,不得静默"
        );
    }

    /// GPU:f16 语义五算子 vs host f32 参考(F2 收口锚;OWL_TEST_DEVICE 门控)
    #[tokio::test]
    async fn gpu_f16_semantic_matches_host() {
        if !crate::testkit::gpu_enabled() {
            owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
            return;
        }
        use crate::testkit::gpu_client;
        let n = 1024usize;
        let x: Vec<f32> = (0..n)
            .map(|i| ((i as f32 * 0.21) - 5.0).sin() * 2.0)
            .collect();
        let yv: Vec<f32> = (0..n)
            .map(|i| ((i as f32 * 0.13) - 1.0).cos() * 1.5)
            .collect();
        let alpha: Vec<f32> = (0..n).map(|i| (i as f32 * 0.01) - 0.5).collect();
        let xb: Vec<u8> = x.iter().flat_map(|f| half_le(*f)).collect();

        let mut gpu = gpu_client().await;
        let shape = crate::contract::Shape::from(vec![n]);
        let dx_b = owl_iface::htod!(gpu, Dtype::F16, &shape, &xb)
            .await
            .expect("htod x");
        let dy_b = owl_iface::htod!(
            gpu,
            Dtype::F16,
            &shape,
            &yv.iter().flat_map(|f| half_le(*f)).collect::<Vec<u8>>()
        )
        .await
        .expect("htod y");
        let da_b = owl_iface::htod!(
            gpu,
            Dtype::F16,
            &shape,
            &alpha.iter().flat_map(|f| half_le(*f)).collect::<Vec<u8>>()
        )
        .await
        .expect("htod alpha");
        // 契约:rmsnorm x/out 皆 r2(行视图)
        let dx = TensorOps::of_block(dx_b.id, Dtype::F16, vec![1, n]);
        let dy = TensorOps::of_block(dy_b.id, Dtype::F16, vec![1, n]);
        let da = TensorOps::of_block(da_b.id, Dtype::F16, vec![n]);

        // y = silu(x + y) * sigmoid(x);z = rmsnorm(y ×w_off, alpha)
        let s1 = dx.add(&dy);
        let s2 = s1.silu();
        let g = dx.sigmoid();
        let m = s2.mul(&g);
        let z = m.rmsnorm(&da, 1e-6, true);
        let bytes = eval_ops(z.step(), &mut gpu).await.expect("eval f16 chain");
        let mut buf = vec![0u8; n * 2];
        gpu.dtoh(&bytes, &mut buf).await.expect("dtoh");
        let got: Vec<f32> = buf
            .chunks_exact(2)
            .map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32())
            .collect();

        // host f32 参考
        let mut max_diff = 0f32;
        for i in 0..n {
            let s = x[i] + yv[i];
            let silu = s / (1.0 + (-s).exp());
            let sig = 1.0 / (1.0 + (-x[i]).exp());
            let m_val = silu * sig;
            // rmsnorm 行内需全行 rms —— 算全行
            let _ = max_diff;
            let _ = m_val;
        }
        let mut sumsq = 0f32;
        for i in 0..n {
            let s = x[i] + yv[i];
            let silu = s / (1.0 + (-s).exp());
            let sig = 1.0 / (1.0 + (-x[i]).exp());
            let mv = silu * sig;
            sumsq += mv * mv;
        }
        let inv = 1.0 / (sumsq / n as f32 + 1e-6).sqrt();
        for (i, g_val) in got.iter().enumerate() {
            let s = x[i] + yv[i];
            let silu = s / (1.0 + (-s).exp());
            let sig = 1.0 / (1.0 + (-x[i]).exp());
            let want = silu * sig * inv * (alpha[i] + 1.0);
            let diff = (g_val - want).abs();
            max_diff = max_diff.max(diff);
            assert!(
                diff < 5e-2 * (1.0 + want.abs()),
                "[{i}] f16 {g_val} vs host {want}"
            );
        }
        eprintln!("[f16 语义链] max_diff = {max_diff:.5}");
        gpu.close().await.expect("关机");
    }

    fn half_le(f: f32) -> [u8; 2] {
        half::f16::from_f32(f).to_le_bytes()
    }

    /// f32 正常路径不受守门影响(回归哨)
    #[tokio::test]
    async fn f32_path_unaffected() {
        let mut face = owl_cpu::CpuFace::new();
        let a = TensorOps::from_host(Dtype::F32, vec![2], &crate::testkit::f32b(&[1.0, 2.0]));
        let b = TensorOps::from_host(Dtype::F32, vec![2], &crate::testkit::f32b(&[3.0, 4.0]));
        let y = a.add(&b);
        let bytes = eval_ops(y.step(), &mut face).await.expect("f32 add");
        let mut buf = vec![0u8; 8];
        face.dtoh(&bytes, &mut buf).await.expect("dtoh");
        let got: Vec<f32> = buf
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        assert_eq!(got, vec![4.0, 6.0]);
    }
}


/// 解释器侧计时（PP 段间流水的 host 成本定位；与 engine 的 `mrec` 同口径）。
pub(crate) fn ev_rec(tag: &str, dur: std::time::Duration) {
    owl_shared::metrics::with_metrics_store(|m| {
        m.timer_record_tag(tag, dur, file!(), line!());
    });
}
