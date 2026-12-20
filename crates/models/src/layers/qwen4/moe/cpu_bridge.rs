//! **graph 内 CPU-miss 协同桥**（2026-12-13；handoff #126）。
//!
//! 目标：GPU 图里只算 resident hit，CPU pool 直接算 miss；两边靠
//! host-mapped `req/done` 计数器在图内会合，**不插 host-op、不关图**。
//!
//! 协议（每层一份）：
//!
//! ```text
//! GPU: publish(ids/x) -> req++  [同一条 captured graph]
//!      hit GEMM ...............（与 CPU 并行）
//!      wait(done >= req)
//!      combine_gpu + Σ w·cpu
//!
//! CPU: poll req -> 只算 expert >= gpu_experts -> 写 parts -> done=req
//! ```
//!
//! 为什么 `req` 自己就是 wait 的 target：捕获图里的标量参数会被烘死，
//! 不能在 host 上每轮改 target；让 GPU publish 把本轮的序号写到 host，
//! wait 核每次回放时从同一块 host 内存读 target ⇒ 同一张图可重复回放。
//!
//! 边界：
//! - 只负责 CPU 计算与结果搬运；路由/mask 由 `MoeCpuPublish` GPU 核完成；
//! - 权重来自 pinned host bank（[`AwqHostPtrs`]），零复制；
//! - 一个 pool 只有一个 dispatcher，按层顺序消费；同一层同时只有一批在飞。

use std::sync::atomic::{fence, AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Weak};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use super::cpu_pool::CpuPool;
use super::cpu_row_pool::{CpuRowPool, ExpertMlpDesc, ExpertTable, RowBatch, RowSlot, RowTask};
use super::paged_cpu::{AwqHostPtrs, QaDesc, QuantAct};
use crate::TensorOps;

/// 一套 captured graph 最多覆盖的 token 行数（decode + DFlash verify）。
pub const CPU_BRIDGE_MAX_T: usize = 16;

/// **层内复用的 host 缓冲**（第 5 刀①，2026-12-18）。
///
/// 旧形每次 consume 现分配：8 miss ⇒ 32 个 f32 段（works）+ 24 个量化 Vec（qa），
/// 每层 ~12 µs 全在 malloc/free 与清零上。现在这些缓冲跟层同寿，只增不减。
#[derive(Default)]
pub struct HostScratch {
    /// 每 entry 3 段 f32：gate 行 / up 行 / act。
    /// down 输出直接写进层内 `host_parts`（publish 已给出 entry 行号），不再
    /// 经本缓冲中转（省掉每层一次 `n × hidden` 拷贝；2026-12-21）。
    buf: Vec<f32>,
    /// x 的 int8 量化（1 行，cols = hidden）。
    xq: Option<QuantAct>,
    /// down 的输入量化：每 expert 1 行，cols = intermediate。
    qa: Vec<QuantAct>,
}

/// **prefill CPU share 的共享缓冲**（2026-12-20；所有层共用一份）。
///
/// 为什么共享：prefill 的 CPU entry 数远大于 decode（t 可达 chunk 长度），
/// 每层一套 `parts[max_entries,H]`×40 层要几 GB pinned；而 prefill 层是流序
/// 串行的 —— GPU 的 layer i combine 一定排在本层 wait 之后、layer i+1 的
/// publish 之前，CPU dispatcher 只在 `req` 递增后才开工 ⇒ 同一时刻至多一层
/// 的共享账在飞（`req/done` 仍逐层独立）。
///
/// 数组布局（全部 host-mapped pinned；GPU 写 / CPU 读或反之）：
/// - `weight[n]` F32：CPU entry = 路由权重；GPU entry = 0（CPU 过滤判据）；
/// - `expert[n]` U32：CPU entry = 专家号；GPU entry = 0；
/// - `xq_x[t,H]` I8 / `xq_scale[t,H/32]` F32 / `xq_sum[t,H/32]` U32：
///   GPU 侧量化好的 QuantAct 三件（CPU 零量化，按行取 `QaDesc`）；
/// - `parts[n,H]` F32：CPU 输出按 **entry 下标** 直接写入（不打包/不拷贝）。
pub struct PrefillShare {
    pub max_t: usize,
    pub max_entries: usize,
    pub hidden: usize,
    pub groups: usize,
    pub weight: TensorOps,
    pub expert: TensorOps,
    pub xq_x: TensorOps,
    pub xq_scale: TensorOps,
    pub xq_sum: TensorOps,
    pub parts: TensorOps,
    pub host_weight: usize,
    pub host_expert: usize,
    pub host_xq_x: usize,
    pub host_xq_scale: usize,
    pub host_xq_sum: usize,
    pub host_parts: usize,
    pub scratch: Mutex<PrefillScratch>,
}

/// prefill CPU consume 的共享 scratch（单 dispatcher 线程顺序访问）。
#[derive(Default)]
pub struct PrefillScratch {
    /// 每 pick 三段 f32：gate 行 / up 行 / act（y 直接写进共享 parts）。
    buf: Vec<f32>,
    qa_x: Vec<i8>,
    qa_scale: Vec<f32>,
    qa_sum: Vec<i32>,
}

/// 每层桥的 host-mapped 账。所有 `TensorOps` 都指向 `host_alloc` 段。
pub struct CpuBridgeLayer {
    pub layer: usize,
    pub gpu_experts: usize,
    pub hidden: usize,
    pub top_k: usize,
    pub max_entries: usize,
    pub max_t: usize,
    /// 每层最多交给 CPU 的 entry 数；0 = 全部 miss。
    pub max_cpu: usize,
    pub ptrs: AwqHostPtrs,

    /// U32[1]：GPU 每 publish 一次 +1（本轮序号 = wait 的 target）。
    pub req: TensorOps,
    /// U32[1]：CPU 完成到哪个序号。
    pub done: TensorOps,
    /// U32[1]：本轮 entries（CPU 据此裁 host 数组）。
    pub n: TensorOps,
    /// U32[1]：CPU 发现错误置 1（不静默；当前只落日志）。
    pub err: TensorOps,
    /// U32[1]：wait 核写 1/0（图内等待结果）。
    pub ok: TensorOps,
    /// U32[max_entries]：entry -> expert id。
    pub expert: TensorOps,
    /// U32[max_entries]：entry -> token row（= entry / top_k）。
    pub row: TensorOps,
    /// F32[max_entries]：CPU entry = 路由权重；GPU entry = 0。
    pub weight: TensorOps,
    /// F32[max_t, hidden]：publish 写的 x（与 GPU 同时算的同一行）。
    pub x: TensorOps,
    /// F32[max_entries, hidden]：CPU 专家未加权输出（combine 直接读 f32）。
    pub parts: TensorOps,

    pub host_req: usize,
    pub host_done: usize,
    pub host_n: usize,
    pub host_err: usize,
    pub host_expert: usize,
    pub host_row: usize,
    pub host_weight: usize,
    pub host_x: usize,
    pub host_parts: usize,

    /// 诊断账：CPU consume 的 wall 时间（只在本桥开启时使用）。
    pub stat_n: AtomicU64,
    pub stat_ns: AtomicU64,
    pub stat_max_ns: AtomicU64,
    /// 累计 entries（= 交给 CPU 的 miss 数）—— 用来把 wall 折成 µs/expert。
    pub stat_entries: AtomicU64,
    /// **裸步（t==1）的 entries**：= 本轮 miss 专家数 ⇒ 命中率 = 1 − ent1/top_k。
    pub stat_entries_t1: AtomicU64,
    /// **distinct 专家数**（2026-12-19）：CPU 腿的真实字节成本 = distinct 专家数
    /// × 1.5 MB（同一专家的多行共享一次权重读）。对照 Strata 的 1.57 distinct/层。
    pub stat_distinct: AtomicU64,
    /// 裸步 consume 次数。
    pub stat_n_t1: AtomicU64,
    /// **verify 窗口（t>1）的 entries**：每窗口 miss 条目数（上限 t×top_k）。
    pub stat_entries_tn: AtomicU64,
    pub stat_n_tn: AtomicU64,
    /// **装载期预建的 expert → (gate, up, down) 描述表**（第 5 刀②）：
    /// 旧形每 consume 现调 `AwqHostPtrs::expert_mlp`（9 次边界校验 + 6 次对齐
    /// 校验/专家）。
    pub expert_desc: ExpertTable,
    /// **层内复用的 host 缓冲**（第 5 刀①；跟层同寿，只增不减）。
    pub host_scratch: Mutex<HostScratch>,
    /// 分相计时（2026-12-18 与 Strata 逐段对账）：各项**互不重叠**，
    /// 和 ≈ `stat_ns`。
    pub stat_meta_ns: AtomicU64,
    pub stat_xcopy_ns: AtomicU64,
    pub stat_xq_ns: AtomicU64,
    pub stat_works_ns: AtomicU64,
    pub stat_qa_ns: AtomicU64,
    pub stat_mk0_ns: AtomicU64,
    pub stat_p0_ns: AtomicU64,
    pub stat_mk1_ns: AtomicU64,
    pub stat_p1_ns: AtomicU64,
    /// 旧 parts 拷贝计时；down 输出直接写入 `host_parts` 后恒 0（字段保留兼容构造点）。
    pub stat_parts_ns: AtomicU64,
    /// **prefill CPU share 共享缓冲**（None = 未开；prefill 仍走纯 GPU ring）。
    pub prefill: Option<Arc<PrefillShare>>,
}

impl CpuBridgeLayer {
    /// 消费本轮请求；成功返回本轮序号，失败上抛（由 dispatcher 落日志 + 解锁图）。
    fn consume(&self, row_pool: &CpuRowPool) -> Result<u32, String> {
        let t_meta = Instant::now();
        let target = read_u32(self.host_req);
        let done = read_u32(self.host_done);
        if target == done {
            return Ok(target);
        }
        if target != done.wrapping_add(1) {
            return Err(format!(
                "CPU bridge 层 {}: req={target} 与 done={done} 不是单步差（重复/丢请求）",
                self.layer
            ));
        }
        // 读端 fence：保证 req 之后的 n/ids/x 都可见。
        fence(Ordering::Acquire);

        let n = read_u32(self.host_n) as usize;
        if n == 0 || !n.is_multiple_of(self.top_k) {
            return Err(format!(
                "CPU bridge 层 {}: n={n} 非法（top_k={}, max_entries={}）",
                self.layer, self.top_k, self.max_entries
            ));
        }
        let t = n / self.top_k;
        // **prefill CPU share**（2026-12-20）：n > max_entries（decode/verify 的
        // n ≤ CPU_BRIDGE_MAX_T·top_k）。走共享缓冲 consume_prefill。
        if n > self.max_entries {
            let Some(pf) = self.prefill.as_ref() else {
                return Err(format!(
                    "CPU bridge 层 {}: n={n} > max_entries={} 且未配置 prefill CPU share 缓冲",
                    self.layer, self.max_entries
                ));
            };
            let _ = t_meta;
            return self.consume_prefill(row_pool, pf, target, n, t);
        }
        self.stat_entries.fetch_add(n as u64, Ordering::Relaxed);
        if t > self.max_t {
            return Err(format!(
                "CPU bridge 层 {}: t={t} > max_t={}",
                self.layer, self.max_t
            ));
        }

        // host 数组是 owner 的 `host_alloc` 段；长度已按 max_entries/max_t 校验。
        let experts = unsafe { std::slice::from_raw_parts(self.host_expert as *const u32, n) };
        let rows = unsafe { std::slice::from_raw_parts(self.host_row as *const u32, n) };
        let cpu_w = unsafe { std::slice::from_raw_parts(self.host_weight as *const f32, n) };

        // 权重 0 = 这条 entry 由 GPU 算（publish 清零）⇒ 本轮没有 CPU 的活。
        let has_cpu = cpu_w.iter().any(|w| *w != 0.0);
        self.stat_meta_ns
            .fetch_add(t_meta.elapsed().as_nanos() as u64, Ordering::Relaxed);
        if !has_cpu {
            return Ok(target);
        }

        // **行并行（任意 t）**：每个 CPU entry = (expert, row)，把 gate/up 的
        // 输出行切段交给持久行池，全部 worker 同时读权重；act+量化折进同一任务。
        // 2026-12-18：T>1（投机 verify）原来走 `CpuJob`（每专家一个 job、每行
        // 重读一遍权重、只占 nexperts 个 worker），实测 verify 一轮 75 ms
        // （1.9 ms/层）⇒ AL 只到 2.0，引擎一直在“深饿 → 降级裸 decode”。
        self.consume_rows(row_pool, target, n, t, experts, rows, cpu_w)
    }
}

impl CpuBridgeLayer {
    /// **行并行 consume（任意 t）**。
    ///
    /// 每个 CPU entry = (expert, row)：gate/up 按 32 输出行切段、down 按 128 行切段，
    /// 全部交给持久行池，worker 并行读权重；act+int8 量化折进 phase 0
    /// （对标 Strata `--stats: quantize 0.000`）。
    ///
    /// 2026-12-18 合并：T>1（投机 verify）原来走 `CpuJob`（每专家一个 job、每行把
    /// 权重再读一遍、只占 nexperts 个 worker），实测 K=64 verify 一轮 **75 ms**
    /// （1.9 ms/层）⇒ AL 只到 2.0、引擎一直“深饿 → 降级裸 decode”。现在只有一条路径。
    ///
    /// 三类缓冲跟层同寿（`HostScratch`）：`xq`（t 行 × hidden 量化）、`qa`（每 entry
    /// 一行 down 输入）、`buf`（每 entry 的 gate/up/act 三段）；down 输出由
    /// phase 1 直接写进 `self.host_parts[entry]`，省掉每层 `parts` 拷贝。
    #[allow(clippy::too_many_arguments)] // 池行/专家映射/权重切片逐项显式传入
    fn consume_rows(
        &self,
        row_pool: &CpuRowPool,
        target: u32,
        n: usize,
        t: usize,
        experts: &[u32],
        rows: &[u32],
        cpu_w: &[f32],
    ) -> Result<u32, String> {
        /// 一个 CPU entry 的三段 scratch 偏移 + 输出行地址 + 权重描述（纯数据，无借用）。
        struct Work {
            row: usize,
            mlp: ExpertMlpDesc,
            g: usize,
            u: usize,
            act: usize,
            y: usize,
        }
        // 同一 expert 的多行要**共享一次权重读**（`gemv_i8_rows_m`）⇒ 任务按
        // (expert, 行段) 发射，slot 区间 = 该 expert 在本轮的所有行（≤ 8 一组）。

        let h = self.hidden;
        let inter = self.ptrs.intermediate;
        // **行段几何**（2026-12-18 复核）：一个 phase-0 任务 = 一个 32 列组
        // （`quantize_group` 按组号写），phase-1 的 `CHUNK_D` 必须整除 hidden。
        if !inter.is_multiple_of(32) || !h.is_multiple_of(128) {
            return Err(format!(
                "CPU bridge 层 {}: intermediate={inter} 必须 32 的整倍、hidden={h} 必须 128 的整倍",
                self.layer
            ));
        }
        let t_idx = Instant::now();
        // (entry, expert, row)；权重为 0 的 entry 由 GPU 算（publish 清过）。
        let mut pick: Vec<(usize, usize, usize)> = Vec::with_capacity(n);
        for i in 0..n {
            if cpu_w[i] == 0.0 {
                continue;
            }
            let e = experts[i] as usize;
            let row = rows[i] as usize;
            if e >= self.ptrs.experts {
                return Err(format!(
                    "CPU bridge 层 {}: expert {e} 越界（experts={}）",
                    self.layer, self.ptrs.experts
                ));
            }
            if row >= t {
                return Err(format!(
                    "CPU bridge 层 {}: row {row} 越界（t={t}）",
                    self.layer
                ));
            }
            if pick.iter().any(|&(_, pe, pr)| pe == e && pr == row) {
                return Err(format!(
                    "CPU bridge 层 {}: (expert {e}, row {row}) 重复（顶层路由不该重复）",
                    self.layer
                ));
            }
            pick.push((i, e, row));
        }
        self.stat_meta_ns
            .fetch_add(t_idx.elapsed().as_nanos() as u64, Ordering::Relaxed);
        // **distinct 专家数**（每层每次 consume 一份）：见 `stat_distinct` 注释。
        {
            let mut exps: [u32; 64] = [u32::MAX; 64];
            let mut nd = 0usize;
            for &(_, e, _) in pick.iter() {
                let e = e as u32;
                if !exps[..nd].contains(&e) {
                    if nd == exps.len() {
                        nd = exps.len() - 1;
                        break;
                    }
                    exps[nd] = e;
                    nd += 1;
                }
            }
            self.stat_distinct.fetch_add(nd as u64, Ordering::Relaxed);
        }
        // **真正的 CPU 条目数**（= 本轮 miss 的 (expert,row) 数；发布的总条目是 t×top_k）
        if t > 1 {
            self.stat_entries_tn
                .fetch_add(pick.len() as u64, Ordering::Relaxed);
            self.stat_n_tn.fetch_add(1, Ordering::Relaxed);
        } else {
            self.stat_entries_t1
                .fetch_add(pick.len() as u64, Ordering::Relaxed);
            self.stat_n_t1.fetch_add(1, Ordering::Relaxed);
        }
        if pick.is_empty() {
            return Ok(target);
        }

        let mut scratch = self
            .host_scratch
            .lock()
            .map_err(|_| format!("CPU bridge 层 {}: scratch 锁中毒", self.layer))?;

        // xq：t 行 × hidden 的 int8 量化。直借 pinned 段（GPU 在等 done，不再写）。
        let t_xq = Instant::now();
        {
            // SAFETY: `host_x` 段长 `max_t × hidden`（owner 分配），t ≤ max_t 已校验。
            let x = unsafe { std::slice::from_raw_parts(self.host_x as *const f32, t * h) };
            let xrows: Vec<&[f32]> = (0..t).map(|r| &x[r * h..(r + 1) * h]).collect();
            match &mut scratch.xq {
                Some(q) => q.requantize(&xrows, h)?,
                None => scratch.xq = Some(QuantAct::quantize(&xrows, h)?),
            }
        }
        self.stat_xq_ns
            .fetch_add(t_xq.elapsed().as_nanos() as u64, Ordering::Relaxed);

        let t_works = Instant::now();
        // 每 entry 3 段（gate 行 / up 行 / act）连续放在层内 scratch；
        // down 输出在 phase 1 直接写进 `host_parts[entry]`（不再中转/拷贝）。
        let per_entry = 3 * inter;
        let need_buf = pick.len() * per_entry;
        // **只增不减**：各层 miss 数不同，旧形每层 shrink 后再 grow 会把整段
        // f32 重新填 0（实际随后全被 worker 覆盖）。容量只增后热路径零清零。
        if scratch.buf.len() < need_buf {
            scratch.buf.resize(need_buf, 0.0f32);
        }
        // 布局不变式：每个 entry 独占 `per_entry` 个 f32（g/inter + u/inter +
        // act/inter），互相不交叠 —— 多个 worker 并行写的前提；down 的输出
        // 行互不交叠另由 `host_parts` 的 entry 下标保证。
        if scratch.buf.len() < need_buf {
            return Err(format!(
                "CPU bridge 层 {}: scratch.buf {} < {}×{per_entry}",
                self.layer,
                scratch.buf.len(),
                pick.len()
            ));
        }
        let buf_ptr = scratch.buf.as_mut_ptr() as usize;
        let mut works: Vec<Work> = Vec::with_capacity(pick.len());
        for (wi, &(entry, e, row)) in pick.iter().enumerate() {
            let mlp = self
                .expert_desc
                .get(e)
                .map_err(|err| format!("CPU bridge 层 {}: {err}", self.layer))?;
            let base = wi * per_entry;
            works.push(Work {
                row,
                mlp,
                g: buf_ptr + base * 4,
                u: buf_ptr + (base + inter) * 4,
                act: buf_ptr + (base + 2 * inter) * 4,
                // SAFETY: publish 写进的 entry ∈ [0,n)，n ≤ max_entries；pinned
                // `host_parts` 长度 = max_entries × hidden，entry 行互不重叠。
                y: self.host_parts + entry * h * 4,
            });
        }
        // expert id → 本轮 slot 下标（works 与 pick 同序）。
        let mut groups: Vec<(usize, Vec<usize>)> = Vec::new();
        for (wi, &(_, e, _)) in pick.iter().enumerate() {
            match groups.iter_mut().find(|(ge, _)| *ge == e) {
                Some((_, list)) => list.push(wi),
                None => groups.push((e, vec![wi])),
            }
        }
        self.stat_works_ns
            .fetch_add(t_works.elapsed().as_nanos() as u64, Ordering::Relaxed);

        // qa：每 entry 一行（cols = intermediate），缓冲跟层同寿、只增不减。
        let t_qa = Instant::now();
        if let Some(q) = scratch.qa.first() {
            if q.cols() != inter {
                return Err(format!(
                    "CPU bridge 层 {}: qa 缓冲 cols={} ≠ intermediate={inter}",
                    self.layer,
                    q.cols()
                ));
            }
        }
        while scratch.qa.len() < pick.len() {
            scratch.qa.push(QuantAct::zeroed(inter)?);
        }
        self.stat_qa_ns
            .fetch_add(t_qa.elapsed().as_nanos() as u64, Ordering::Relaxed);

        const CHUNK_GU: usize = 32;
        const CHUNK_D: usize = 128;
        /// 一个任务最多带几行激活（C 核 `owl_awq_gemv_i8_rows_m` 的上限 8）。
        const MAX_M: usize = 8;

        // **slot 表按 expert 分组重排**（同一 expert 的多行要共享一次权重读）。
        let t_mk0 = Instant::now();
        let mut batch_slots: Vec<RowSlot> = Vec::with_capacity(pick.len());
        let mut ginfo: Vec<(ExpertMlpDesc, usize, usize)> = Vec::with_capacity(groups.len());
        // 每个 slot 对应的原始 `pick` 下标（`works`/`scratch.qa` 的索引）。
        // **必须保存**：phase 0 写 `scratch.qa[wi]`，phase 1 按 slot 顺序读时若直接
        // 拿 slot 下标去索引（旧码 `scratch.qa[k]`），当同一 expert 跨 token 重复、
        // 分组重排后 `slot_wi[k] != k` ⇒ 读成别的 entry 的激活（实测 spec verify
        // t>1 输出退化 `!`；K64 bridge 档质量门抓到）。
        let mut slot_wi: Vec<usize> = Vec::with_capacity(pick.len());
        for (_e, idxs) in groups.iter() {
            let start = batch_slots.len();
            for &wi in idxs {
                let w = &works[wi];
                let xq = scratch
                    .xq
                    .as_ref()
                    .ok_or_else(|| format!("CPU bridge 层 {}: xq 缺位", self.layer))?
                    .row_desc(w.row)?;
                batch_slots.push(RowSlot {
                    xq: Some(xq),
                    qa: Some(scratch.qa[wi].desc()),
                    g: w.g,
                    u: w.u,
                    act: w.act,
                    y: w.y,
                });
                slot_wi.push(wi);
            }
            ginfo.push((works[idxs[0]].mlp, start, idxs.len()));
        }
        // phase 1 要用的 y 段地址（batch_slots 随后被 move 进 b0）。
        let y_addr: Vec<usize> = batch_slots.iter().map(|s| s.y).collect();

        // phase 0: gate/up 行段 + act/silu + int8 量化（全在 worker 里）。
        let mut tasks =
            Vec::with_capacity(ginfo.len() * inter.div_ceil(CHUNK_GU) * MAX_M.div_ceil(1));
        for (mlp, start, len) in ginfo.iter() {
            for sub in (0..*len).step_by(MAX_M) {
                let n = (*len - sub).min(MAX_M);
                for r0 in (0..inter).step_by(CHUNK_GU) {
                    let r1 = (r0 + CHUNK_GU).min(inter);
                    tasks.push(RowTask {
                        phase: 0,
                        expert: 0,
                        gate: mlp.gate,
                        up: mlp.up,
                        down: mlp.down,
                        r0,
                        r1,
                        slot0: start + sub,
                        nslots: n,
                    });
                }
            }
        }
        let b0 = RowBatch::new(tasks, batch_slots);
        self.stat_mk0_ns
            .fetch_add(t_mk0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        let t_p0 = Instant::now();
        row_pool.run(Arc::new(b0))?;
        self.stat_p0_ns
            .fetch_add(t_p0.elapsed().as_nanos() as u64, Ordering::Relaxed);

        // phase 1: down 行段（输入 = phase 0 worker 量化好的 qa）。
        let t_mk1 = Instant::now();
        let mut slots1: Vec<RowSlot> = Vec::with_capacity(pick.len());
        let mut tasks = Vec::with_capacity(ginfo.len() * h.div_ceil(CHUNK_D) * MAX_M);
        for (mlp, start, len) in ginfo.iter() {
            let base = slots1.len();
            for k in *start..(*start + *len) {
                slots1.push(RowSlot {
                    qa: Some(scratch.qa[slot_wi[k]].desc()),
                    y: y_addr[k],
                    ..Default::default()
                });
            }
            for sub in (0..*len).step_by(MAX_M) {
                let n = (*len - sub).min(MAX_M);
                for r0 in (0..h).step_by(CHUNK_D) {
                    let r1 = (r0 + CHUNK_D).min(h);
                    tasks.push(RowTask {
                        phase: 1,
                        expert: 0,
                        gate: mlp.gate,
                        up: mlp.up,
                        down: mlp.down,
                        r0,
                        r1,
                        slot0: base + sub,
                        nslots: n,
                    });
                }
            }
        }
        let b1 = RowBatch::new(tasks, slots1);
        self.stat_mk1_ns
            .fetch_add(t_mk1.elapsed().as_nanos() as u64, Ordering::Relaxed);
        let t_p1 = Instant::now();
        row_pool.run(Arc::new(b1))?;
        self.stat_p1_ns
            .fetch_add(t_p1.elapsed().as_nanos() as u64, Ordering::Relaxed);

        // down 已由 phase 1 直接写进 `host_parts[entry]`（同一 pinned 段，
        // 不再做逐行拷贝）；释放 scratch 后 fence 让 GPU wait 看到全部 CPU 写。
        drop(scratch);
        fence(Ordering::Release);
        Ok(target)
    }
}

impl CpuBridgeLayer {
    /// **prefill CPU share consume**（2026-12-20）：读共享 host 账（GPU publish
    /// 已写），把 CPU entry 按 expert 分组送行池（同一 expert 多行共享权重读，
    /// 每任务 ≤ MAX_M=8 行）；x 的 QuantAct 由 GPU 预量化（`pf.host_xq_*` 按
    /// 行取 `QaDesc`，零拷贝），down 输出由 worker **直接写进** `pf.host_parts`
    /// 的 entry 行（不经过 scratch 拷贝）。
    fn consume_prefill(
        &self,
        row_pool: &CpuRowPool,
        pf: &PrefillShare,
        target: u32,
        n: usize,
        t: usize,
    ) -> Result<u32, String> {
        const CHUNK_GU: usize = 32;
        const CHUNK_D: usize = 128;
        const MAX_M: usize = 8;
        let h = self.hidden;
        let inter = self.ptrs.intermediate;
        let k = self.top_k;
        if t == 0 || t > pf.max_t || n > pf.max_entries {
            return Err(format!(
                "CPU prefill share 层 {}: n={n} t={t} 越界（max_t={} max_entries={}）",
                self.layer, pf.max_t, pf.max_entries
            ));
        }
        if k == 0 || t != n / k || n != t * k {
            return Err(format!(
                "CPU prefill share 层 {}: n={n} 不是 t={t}×top_k={k}",
                self.layer
            ));
        }
        if !inter.is_multiple_of(32) || !h.is_multiple_of(128) {
            return Err(format!(
                "CPU prefill share 层 {}: intermediate={inter} 必须 32 的整倍、hidden={h} 必须 128 的整倍",
                self.layer
            ));
        }
        let t_all = Instant::now();
        let t_meta = Instant::now();
        // SAFETY: 共享 host 段长 max_entries（loader 分配且不 realloc）；n ≤ max_entries。
        let hw = unsafe { std::slice::from_raw_parts(pf.host_weight as *const f32, n) };
        let he = unsafe { std::slice::from_raw_parts(pf.host_expert as *const u32, n) };
        let mut pick: Vec<(usize, usize, usize)> = Vec::new(); // (entry, expert, row)
        for i in 0..n {
            if hw[i] == 0.0 {
                continue;
            }
            let e = he[i] as usize;
            if e >= self.ptrs.experts {
                return Err(format!(
                    "CPU prefill share 层 {}: expert {e} 越界（experts={}）",
                    self.layer, self.ptrs.experts
                ));
            }
            let row = i / k;
            if row >= t {
                return Err(format!(
                    "CPU prefill share 层 {}: row {row} 越界（t={t}）",
                    self.layer
                ));
            }
            // 注：不再做 O(P²) 的「(expert,row) 重复」扫描（share=0.875 时
            // P≈4000 ⇒ 2.2ms/层纯 CPU 税）。即使顶层路由真重复同一
            // (expert,row)，两条 entry 各自写自己的 parts 行、combine 各加各的
            // 权重 —— 语义正确，不需要在这里拦。
            pick.push((i, e, row));
        }
        let meta_ns = t_meta.elapsed().as_nanos() as u64;
        if pick.is_empty() {
            owl_shared::log_info!(
                "cpu-bridge-pf",
                "layer {} t={t} entries={n} cpu=0（本轮无 CPU entry）",
                self.layer
            );
            return Ok(target);
        }
        // O(P) 分组：expert -> group idx（E ≤ 1024；替代 O(P·distinct) 的 find）
        let mut gidx: Vec<i32> = vec![-1; self.ptrs.experts];
        let mut groups: Vec<(usize, Vec<usize>)> = Vec::new();
        for (wi, &(_, e, _)) in pick.iter().enumerate() {
            let g = gidx[e];
            if g >= 0 {
                groups[g as usize].1.push(wi);
            } else {
                gidx[e] = groups.len() as i32;
                groups.push((e, vec![wi]));
            }
        }
        let distinct = groups.len();
        let p = pick.len();
        let mut scratch = pf
            .scratch
            .lock()
            .map_err(|_| format!("CPU prefill share 层 {}: scratch 锁中毒", self.layer))?;
        // 只增不减：P 随层/分块变化，shrink→grow 会每次把数 MB 的 f32 重填 0；
        // 随后 worker 会把实际用到的 g/u/act 全写一遍，无需清零。
        let need_buf = p * 3 * inter;
        if scratch.buf.len() < need_buf {
            scratch.buf.resize(need_buf, 0.0f32);
        }
        if scratch.qa_x.len() < p * inter {
            scratch.qa_x.resize(p * inter, 0i8);
        }
        let gi = inter / 32;
        if scratch.qa_scale.len() < p * gi {
            scratch.qa_scale.resize(p * gi, 0.0f32);
        }
        if scratch.qa_sum.len() < p * gi {
            scratch.qa_sum.resize(p * gi, 0i32);
        }
        let buf_ptr = scratch.buf.as_mut_ptr() as usize;
        let qax_ptr = scratch.qa_x.as_mut_ptr() as usize;
        let qas_ptr = scratch.qa_scale.as_mut_ptr() as usize;
        let qasu_ptr = scratch.qa_sum.as_mut_ptr() as usize;
        let hg = h / 32;
        let mut slots: Vec<RowSlot> = Vec::with_capacity(p);
        let mut tasks0: Vec<RowTask> = Vec::new();
        let mut tasks1: Vec<RowTask> = Vec::new();
        let mut start = 0usize;
        for (e, idxs) in groups.iter() {
            let mlp = self
                .expert_desc
                .get(*e)
                .map_err(|err| format!("CPU prefill share 层 {}: {err}", self.layer))?;
            for &wi in idxs.iter() {
                let (entry, _, row) = pick[wi];
                let xq = QaDesc {
                    x: pf.host_xq_x + row * h,
                    scale: pf.host_xq_scale + row * hg * 4,
                    group_sum: pf.host_xq_sum + row * hg * 4,
                    cols: h,
                };
                let qa = QaDesc {
                    x: qax_ptr + wi * inter,
                    scale: qas_ptr + wi * gi * 4,
                    group_sum: qasu_ptr + wi * gi * 4,
                    cols: inter,
                };
                let base = buf_ptr + wi * 3 * inter * 4;
                slots.push(RowSlot {
                    xq: Some(xq),
                    qa: Some(qa),
                    g: base,
                    u: base + inter * 4,
                    act: base + 2 * inter * 4,
                    y: pf.host_parts + entry * h * 4,
                });
            }
            let len = idxs.len();
            for sub in (0..len).step_by(MAX_M) {
                let m = (len - sub).min(MAX_M);
                for r0 in (0..inter).step_by(CHUNK_GU) {
                    let r1 = (r0 + CHUNK_GU).min(inter);
                    tasks0.push(RowTask {
                        phase: 0,
                        expert: *e,
                        gate: mlp.gate,
                        up: mlp.up,
                        down: mlp.down,
                        r0,
                        r1,
                        slot0: start + sub,
                        nslots: m,
                    });
                }
                for r0 in (0..h).step_by(CHUNK_D) {
                    let r1 = (r0 + CHUNK_D).min(h);
                    tasks1.push(RowTask {
                        phase: 1,
                        expert: *e,
                        gate: mlp.gate,
                        up: mlp.up,
                        down: mlp.down,
                        r0,
                        r1,
                        slot0: start + sub,
                        nslots: m,
                    });
                }
            }
            start += len;
        }
        let t_p0 = Instant::now();
        row_pool.run(Arc::new(RowBatch::new(tasks0, slots.clone())))?;
        let p0_ns = t_p0.elapsed().as_nanos() as u64;
        let t_p1 = Instant::now();
        row_pool.run(Arc::new(RowBatch::new(tasks1, slots)))?;
        let p1_ns = t_p1.elapsed().as_nanos() as u64;
        drop(scratch);
        // 输出在 pinned host 段：Release fence 让 dispatcher 的 done 写排在 parts 之后。
        fence(Ordering::Release);
        let total_ns = t_all.elapsed().as_nanos() as u64;
        owl_shared::log_info!(
            "cpu-bridge-pf",
            "layer {} t={t} n={n} cpu_entries={p} experts={distinct} total={:.3}ms p0={:.3} p1={:.3} meta={:.1}µs",
            self.layer,
            total_ns as f64 / 1e6,
            p0_ns as f64 / 1e6,
            p1_ns as f64 / 1e6,
            meta_ns as f64 / 1e3
        );
        Ok(target)
    }
}

fn read_u32(addr: usize) -> u32 {
    // SAFETY: owner 的 `host_alloc` 段，至少 4B；volatile 读避免编译器缓存。
    unsafe { std::ptr::read_volatile(addr as *const u32) }
}

fn write_u32(addr: usize, v: u32) {
    // SAFETY: 同上；只有一个 dispatcher 写 done/err。
    unsafe { std::ptr::write_volatile(addr as *mut u32, v) };
}

/// 整模桥：一个 dispatcher + 共享 CPU pool。
pub struct CpuBridgeRuntime {
    layers: Vec<Arc<CpuBridgeLayer>>,
    row_pool: Arc<CpuRowPool>,
    closed: Arc<AtomicBool>,
    handle: Mutex<Option<JoinHandle<()>>>,
}

impl CpuBridgeRuntime {
    pub fn start(
        pool: Arc<CpuPool>,
        layers: Vec<Arc<CpuBridgeLayer>>,
    ) -> Result<Arc<Self>, String> {
        if layers.is_empty() {
            return Err("CpuBridgeRuntime: 至少需要一层".into());
        }
        let closed = Arc::new(AtomicBool::new(false));
        let row_pool = Arc::new(CpuRowPool::new(pool.threads())?);
        // `pool` 只用来定线程数：连接收（`CpuJob` 每专家一个 job）已被行池取代。
        drop(pool);
        let shared = Arc::new(Self {
            layers: layers.clone(),
            row_pool,
            closed: Arc::clone(&closed),
            handle: Mutex::new(None),
        });
        let worker_shared = Arc::downgrade(&shared);
        let handle = std::thread::Builder::new()
            .name("owl-cpu-bridge".into())
            .spawn(move || {
                // **dispatcher 钉 core 0**（2026-12-18）：行池的 20 个 worker 各钉
                // core 1..20 并常驻自旋，这里把 dispatcher 与它们分开。
                // 实测：钉核**没有**改变 host 相位耗时（mkn 仍 6.9 µs）——所以那个
                // “host 相位比隔离基准慢 4×”不是钉核能治的；保留仅为了“不跟随迁移”
                // 的确定性（台账 §11 已记下这次空追）。
                #[cfg(target_os = "linux")]
                unsafe {
                    let mut set: libc::cpu_set_t = std::mem::zeroed();
                    libc::CPU_SET(0, &mut set);
                    if libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set) != 0
                    {
                        owl_shared::log_warn!(
                            "cpu-bridge",
                            "dispatcher pin 到 core 0 失败（继续跑，未钉核）"
                        );
                    }
                }
                dispatch(worker_shared)
            })
            .map_err(|e| format!("CpuBridgeRuntime: 启动 dispatcher 失败: {e}"))?;
        *shared
            .handle
            .lock()
            .map_err(|_| "CpuBridgeRuntime: handle mutex poisoned".to_string())? = Some(handle);
        Ok(shared)
    }

    pub fn layer(&self, i: usize) -> Option<Arc<CpuBridgeLayer>> {
        self.layers.get(i).cloned()
    }

    pub fn read_errors(&self) -> Vec<usize> {
        self.layers
            .iter()
            .filter(|l| read_u32(l.host_err) != 0)
            .map(|l| l.layer)
            .collect()
    }
}

impl Drop for CpuBridgeRuntime {
    fn drop(&mut self) {
        self.closed.store(true, Ordering::SeqCst);
        if let Ok(mut h) = self.handle.lock() {
            if let Some(handle) = h.take() {
                let _ = handle.join();
            }
        }
    }
}

fn dispatch(shared: Weak<CpuBridgeRuntime>) {
    loop {
        let Some(shared) = shared.upgrade() else {
            return;
        };
        if shared.closed.load(Ordering::Acquire) {
            return;
        }
        let mut worked = false;
        for layer in &shared.layers {
            let target = read_u32(layer.host_req);
            if target == read_u32(layer.host_done) {
                continue;
            }
            worked = true;
            // prefill CPU share 的 consume 自己打 `[cpu-bridge-pf]` 行；不混进
            // decode 的 stat_n/分相均值。
            let prefill_call = read_u32(layer.host_n) as usize > layer.max_entries;
            let t0 = Instant::now();
            match layer.consume(&shared.row_pool) {
                Ok(seq) => {
                    if prefill_call {
                        write_u32(layer.host_done, seq);
                        continue;
                    }
                    let ns = t0.elapsed().as_nanos() as u64;
                    let n = layer.stat_n.fetch_add(1, Ordering::Relaxed) + 1;
                    layer.stat_ns.fetch_add(ns, Ordering::Relaxed);
                    layer.stat_max_ns.fetch_max(ns, Ordering::Relaxed);
                    if n % 32 == 0 {
                        let total = layer.stat_ns.load(Ordering::Relaxed);
                        let us = |a: &AtomicU64| a.load(Ordering::Relaxed) as f64 / n as f64 / 1e3;
                        owl_shared::log_info!(
                            "cpu-bridge",
                            "layer {} consume n={} avg={:.3}ms max={:.3}ms ent/call={:.2} µs/exp={:.1} \
                             ‖ meta={:.2} xcopy={:.2} xq={:.1} works={:.1} qa={:.1} \
                             mk0={:.1} p0={:.1} mk1={:.1} p1={:.1} parts={:.1} µs · dist/call={:.2} · 裸步 miss={:.2} · verify miss={:.1}（上限 {}×{}）",

                            layer.layer,
                            n,
                            total as f64 / n as f64 / 1e6,
                            layer.stat_max_ns.load(Ordering::Relaxed) as f64 / 1e6,
                            layer.stat_entries.load(Ordering::Relaxed) as f64 / n as f64,
                            total as f64 / layer.stat_entries.load(Ordering::Relaxed).max(1) as f64 / 1e3,
                            us(&layer.stat_meta_ns),
                            us(&layer.stat_xcopy_ns),
                            us(&layer.stat_xq_ns),
                            us(&layer.stat_works_ns),
                            us(&layer.stat_qa_ns),
                            us(&layer.stat_mk0_ns),
                            us(&layer.stat_p0_ns),
                            us(&layer.stat_mk1_ns),
                            us(&layer.stat_p1_ns),
                            us(&layer.stat_parts_ns),
                            layer.stat_distinct.load(Ordering::Relaxed) as f64 / n.max(1) as f64,
                            layer.stat_entries_t1.load(Ordering::Relaxed) as f64
                                / layer.stat_n_t1.load(Ordering::Relaxed).max(1) as f64,
                            layer.stat_entries_tn.load(Ordering::Relaxed) as f64
                                / layer.stat_n_tn.load(Ordering::Relaxed).max(1) as f64,
                            layer.max_t,
                            layer.top_k
                        );
                    }
                    write_u32(layer.host_done, seq)
                }
                Err(e) => {
                    owl_shared::log_error!("cpu-bridge", "{e}");
                    write_u32(layer.host_err, 1);
                    // 必须解锁图，否则 GPU 永远自旋；错误已落在 err 账上。
                    write_u32(layer.host_done, target);
                }
            }
        }
        drop(shared);
        if !worked {
            std::thread::sleep(Duration::from_micros(20));
        }
    }
}
