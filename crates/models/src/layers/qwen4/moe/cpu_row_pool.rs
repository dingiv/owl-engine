//! **持久 spin 行并行池**（2026-12-13；对标 Strata `ExpertPool::run_split`）。
//!
//! 为什么不用 Rayon：Rayon 在层间空闲时会睡，40 层每层唤醒 8 个 worker 的
//! 延迟把 C AVX2 行并行的收益吃光（实测 `owl_moe_cpu_wait_u32` 298µs/层）。
//! 本池的 worker 在 epoch 上自旋，超过 `SPIN_LIMIT` 才 park；GPU 连续回放
//! 时层间只有 ~0.2ms，worker 一直是热的。
//!
//! 任务粒度 = 一个 expert 的一段输出行：
//! - phase 0：gate/up 行段，写各自 `g/u` 缓冲；
//! - phase 1：down 行段，写 `y`。
//!   host 在两相之间做 act 量化（一步 barrier 是模型语义，不是实现偷懒）。
//!
//! 安全边界：
//! - task 里的输出地址是 host 在 `run()` 期间保持存活的 `Vec` 裸地址；
//!   worker 只写自己的 `[r0,r1)`，host 等 `done` 后才读；
//! - 权重/act 地址来自 owner 的 pinned host bank 或 host `Vec`，生命周期覆盖
//!   整个 `run()`。

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

use super::paged_cpu::{AwqExpert, AwqHostPtrs, QaDesc};

/// 一个 AWQ expert 的裸描述（worker 侧按 owner 生命周期重建 slice）。
#[derive(Clone, Copy)]
pub struct ExpertDesc {
    w: usize,
    scale: usize,
    zp: usize,
    rows: usize,
    cols: usize,
}

impl ExpertDesc {
    pub fn new(e: &AwqExpert<'_>) -> Self {
        Self {
            w: e.w.as_ptr() as usize,
            scale: e.scale.as_ptr() as usize,
            zp: e.zp.as_ptr() as usize,
            rows: e.rows,
            cols: e.cols,
        }
    }

    /// SAFETY: 调用方保证 owner 在 `run()` 期间存活，且描述来自同一 `AwqExpert`。
    unsafe fn expert<'a>(&self) -> AwqExpert<'a> {
        let groups = self.cols / 32;
        AwqExpert {
            w: std::slice::from_raw_parts(self.w as *const u8, self.rows * (self.cols / 2)),
            scale: std::slice::from_raw_parts(self.scale as *const u16, self.rows * groups),
            zp: std::slice::from_raw_parts(self.zp as *const u32, (self.rows / 8) * groups),
            rows: self.rows,
            cols: self.cols,
        }
    }
}

/// 一个专家的 `(gate, up, down)` 三件套描述。
#[derive(Clone, Copy)]
pub struct ExpertMlpDesc {
    pub gate: ExpertDesc,
    pub up: ExpertDesc,
    pub down: ExpertDesc,
}

/// **装载期预建的 expert → 三件套表**（2026-12-18）。
///
/// 旧形每次 consume 现调 `AwqHostPtrs::expert_mlp`：每个 miss expert 要 9 次
/// `HostRegion::bytes_at`（边界+指针校验）+ 6 次对齐校验 + 3 个 view 构造，
/// 8 miss ⇒ 每层 ~5 µs 纯校验开销。这张表把同一套校验摊到**装载期一次**，
/// 热路径只剩一次索引。
///
/// 不变式：pinned host bank 在进程生命周期内常驻且不 realloc（`build_awq`
/// 一次分配），所以这里缓存的是**稳定地址**。
pub struct ExpertTable {
    mlp: Vec<ExpertMlpDesc>,
}

impl ExpertTable {
    pub fn build(ptrs: &AwqHostPtrs) -> Result<Self, String> {
        if ptrs.experts == 0 {
            return Err("ExpertTable: experts=0".into());
        }
        let mut mlp = Vec::with_capacity(ptrs.experts);
        for e in 0..ptrs.experts {
            let (gate, up, down) = ptrs.expert_mlp(e)?;
            mlp.push(ExpertMlpDesc {
                gate: ExpertDesc::new(&gate),
                up: ExpertDesc::new(&up),
                down: ExpertDesc::new(&down),
            });
        }
        Ok(Self { mlp })
    }

    pub fn len(&self) -> usize {
        self.mlp.len()
    }

    pub fn is_empty(&self) -> bool {
        self.mlp.is_empty()
    }

    pub fn get(&self, e: usize) -> Result<ExpertMlpDesc, String> {
        self.mlp
            .get(e)
            .copied()
            .ok_or_else(|| format!("ExpertTable: expert {e} 越界（experts={}）", self.mlp.len()))
    }
}

/// 一个 **(expert, row)** entry 的缓冲描述（纯数据；owner 保活到 `run()` 结束）。
///
/// 2026-12-18：任务粒度从「(expert,row) × 行段」改成「(expert) × 行段 × 该
/// expert 的全部行」——因为投机 verify 一次要算 t 行，**同一个专家的权重只该读
/// 一遍**（`gemv_i8_rows_m`，见 `cpu_avx2.c`）。旧形每行重读 ⇒ K=64 verify 的
/// CPU 腿 760 µs/层。
#[derive(Clone, Copy, Default)]
pub struct RowSlot {
    /// phase 0 的输入激活（该 entry 的 row）。
    pub xq: Option<QaDesc>,
    /// phase 1 的 down 输入（phase 0 的 worker 写）。
    pub qa: Option<QaDesc>,
    /// 三段输出缓冲基址（gate 行 / up 行 / act / down 输出，各自连续）。
    pub g: usize,
    pub u: usize,
    pub act: usize,
    pub y: usize,
}

/// 一个行段任务：一个组的 `groups[group]` 一段输出行 × `slots` 里的若干激活行（≤ 8）。
///
/// **紧凑任务**（2026-12-22）：旧形每条任务内嵌 gate/up/down 三份 `ExpertDesc`
///（~120B，按 r0 段重复 16 次）⇒ 每相构建 ~16KB 任务结构、worker claim 也拷
/// 同样多字节。现在任务只存 `group` 下标（`RowBatch::groups` 每专家一份），
/// 任务缩到 ~48B；数值/任务划分/调度序不变。
#[derive(Clone, Copy)]
pub struct RowTask {
    pub phase: u8,
    /// `RowBatch::groups[group]`（该任务的 gate/up/down 三件套）。
    pub group: usize,
    pub r0: usize,
    pub r1: usize,
    /// `RowBatch::slots[slot0 .. slot0 + nslots]`。
    pub slot0: usize,
    pub nslots: usize,
}

/// 一相的全部任务 + 每 entry 的缓冲描述 + 每组专家描述。
pub struct RowBatch {
    pub tasks: Vec<RowTask>,
    pub slots: Vec<RowSlot>,
    pub groups: Vec<ExpertMlpDesc>,
    /// **dataflow 依赖**（Strata `flow_phase` 同形）：`gu_expect[g]` = 组 g 的
    /// phase0 任务数；phase1 任务开工前自旋等 `gu_done[g] == gu_expect[g]`。
    /// 空 = 旧 barriered 语义（全部任务可直接跑）。
    pub gu_expect: Vec<u32>,
    pub gu_done: Vec<AtomicU32>,
}

impl RowBatch {
    pub fn new(tasks: Vec<RowTask>, slots: Vec<RowSlot>, groups: Vec<ExpertMlpDesc>) -> Self {
        Self { tasks, slots, groups, gu_expect: Vec::new(), gu_done: Vec::new() }
    }
    /// **单批 dataflow**：tasks 前段 phase0、后段 phase1；phase1 只等自己组的
    /// phase0（等价 Strata `CpuExperts::flow_phase`，去掉中途全局 barrier）。
    pub fn new_flow(
        tasks: Vec<RowTask>,
        slots: Vec<RowSlot>,
        groups: Vec<ExpertMlpDesc>,
        gu_expect: Vec<u32>,
    ) -> Self {
        let gu_done = (0..gu_expect.len()).map(|_| AtomicU32::new(0)).collect();
        Self { tasks, slots, groups, gu_expect, gu_done }
    }
}

/// phase0 任务完成后记组计数（错误也记，避免 phase1 等者死锁；错误由 run 上抛）。
fn note_flow_done(batch: &RowBatch, t: &RowTask) {
    if t.phase == 0 && !batch.gu_done.is_empty() {
        if let Some(c) = batch.gu_done.get(t.group) {
            c.fetch_add(1, Ordering::Release);
        }
    }
}

const SPIN_LIMIT: u32 = 400_000;

/// 一相的完成计数（2026-12-23）：**不再用每 worker 入场旗/phase_closed**。
///
/// `done` 同时计任务完成数与 worker 离场数：host 等
/// `done == n_tasks + threads` ⇒ 全部 worker 已离开本相，batch 借用安全。
/// host 不再逐 cache line 扫 20 个 SeqCst 旗；worker 也只做一次 `done+1`。
struct State {}

#[repr(C, align(64))]
struct Shared {
    /// 冷路径（park/wake）才用；热路径不锁。
    state: Mutex<State>,
    cv: Condvar,
    epoch: AtomicU64,
    _pad0: [u8; 56],
    next: AtomicUsize,
    _pad1: [u8; 56],
    done: AtomicUsize,
    _pad2: [u8; 56],
    /// 当前 batch 的裸指针（host 借出 `&RowBatch` 直到全部 worker 离场）。
    batch_ptr: AtomicPtr<RowBatch>,
    /// 错误只在失败时进锁；常态零锁。
    err: Mutex<Option<String>>,
    has_err: AtomicBool,
    _pad3: [u8; 56],
    /// 池关闭（Drop）。
    closed: AtomicBool,
}

impl Shared {
    fn new(_threads: usize) -> Self {
        Self {
            state: Mutex::new(State {}),
            cv: Condvar::new(),
            epoch: AtomicU64::new(0),
            _pad0: [0; 56],
            next: AtomicUsize::new(0),
            _pad1: [0; 56],
            done: AtomicUsize::new(0),
            _pad2: [0; 56],
            batch_ptr: AtomicPtr::new(std::ptr::null_mut()),
            err: Mutex::new(None),
            has_err: AtomicBool::new(false),
            _pad3: [0; 56],
            closed: AtomicBool::new(false),
        }
    }
    fn record_error(&self, e: String) {
        if let Ok(mut slot) = self.err.lock() {
            if slot.is_none() {
                *slot = Some(e);
            }
        }
        self.has_err.store(true, Ordering::Release);
    }
}

/// 持久 worker 池。
pub struct CpuRowPool {
    shared: Arc<Shared>,
    handles: Vec<JoinHandle<()>>,
    threads: usize,
}

impl CpuRowPool {
    pub fn new(threads: usize) -> Result<Self, String> {
        if threads == 0 || threads > 256 {
            return Err(format!("CpuRowPool: threads={threads} 必须在 [1,256]"));
        }
        let shared = Arc::new(Shared::new(threads));
        let mut handles = Vec::with_capacity(threads);
        for i in 0..threads {
            let sh = Arc::clone(&shared);
            let h = std::thread::Builder::new()
                .name(format!("owl-cpu-row-{i}"))
                .spawn(move || {
                    // Strata 的池把 worker 钉在物理核上：不钉时 host/迁移会抢核，
                    // 实测同一核数下带宽掉 ~1.35×。这里留 core 0 给 host/dispatcher，
                    // worker i 钉到 i+1；失败只告警，不改变计算语义。
                    #[cfg(target_os = "linux")]
                    unsafe {
                        let mut set: libc::cpu_set_t = std::mem::zeroed();
                        libc::CPU_SET(i + 1, &mut set);
                        if libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set)
                            != 0
                        {
                            owl_shared::log_warn!(
                                "cpu-row",
                                "worker {i} pin 到 core {} 失败（继续跑，未钉核）",
                                i + 1
                            );
                        }
                    }
                    worker(sh, i)
                })
                .map_err(|e| format!("CpuRowPool: 启动 worker {i} 失败: {e}"))?;
            handles.push(h);
        }
        Ok(Self {
            shared,
            handles,
            threads,
        })
    }

    pub fn threads(&self) -> usize {
        self.threads
    }

    /// 发布一相并等全部任务完成；`batch` 借用到全部 worker 离场为止。
    pub fn run(&self, batch: &RowBatch) -> Result<(), String> {
        if batch.tasks.is_empty() {
            return Ok(());
        }
        let n = batch.tasks.len();
        let shared = &self.shared;
        shared.has_err.store(false, Ordering::Relaxed);
        {
            let _st = shared
                .state
                .lock()
                .map_err(|_| "CpuRowPool: state mutex poisoned".to_string())?;
            shared.done.store(0, Ordering::Relaxed);
            shared.next.store(0, Ordering::Relaxed);
            shared
                .batch_ptr
                .store(batch as *const RowBatch as *mut RowBatch, Ordering::Relaxed);
            shared.epoch.fetch_add(1, Ordering::Release);
            shared.cv.notify_all();
        }

        // host 也 drain；worker 每相离场各 `done+1`。
        loop {
            let idx = shared.next.fetch_add(1, Ordering::Relaxed);
            if idx >= n {
                break;
            }
            let task = batch.tasks[idx];
            let res = catch_unwind(AssertUnwindSafe(|| run_task(batch, &task)))
                .unwrap_or_else(|_| Err("CpuRowPool: host panic（已捕获）".to_string()));
            if let Err(e) = res {
                shared.record_error(e);
            }
            note_flow_done(batch, &task);
            shared.done.fetch_add(1, Ordering::AcqRel);
        }
        let target = n + self.threads;
        let mut spins = 0u32;
        while shared.done.load(Ordering::Acquire) < target {
            if spins < 200_000 {
                std::hint::spin_loop();
                spins += 1;
            } else if spins < 210_000 {
                std::thread::yield_now();
                spins += 1;
            } else {
                std::thread::sleep(Duration::from_micros(20));
            }
        }
        shared.batch_ptr.store(std::ptr::null_mut(), Ordering::Relaxed);
        if shared.has_err.swap(false, Ordering::AcqRel) {
            let mut slot = shared
                .err
                .lock()
                .map_err(|_| "CpuRowPool: err mutex poisoned".to_string())?;
            if let Some(e) = slot.take() {
                return Err(e);
            }
            return Err("CpuRowPool: 任务报错但错误槽为空".to_string());
        }
        Ok(())
    }
}

impl Drop for CpuRowPool {
    fn drop(&mut self) {
        self.shared.closed.store(true, Ordering::SeqCst);
        self.shared.epoch.fetch_add(1, Ordering::Release);
        self.shared.cv.notify_all();
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

fn worker(shared: Arc<Shared>, _wi: usize) {
    let mut seen = 0u64;
    loop {
        if shared.closed.load(Ordering::Acquire) {
            return;
        }
        // 热路径：epoch 自旋；层间 ~0.2ms，不会睡。
        let mut spins = 0u32;
        while shared.epoch.load(Ordering::Acquire) == seen {
            if shared.closed.load(Ordering::Acquire) {
                return;
            }
            std::hint::spin_loop();
            spins += 1;
            if spins >= SPIN_LIMIT {
                let mut st = match shared.state.lock() {
                    Ok(st) => st,
                    Err(_) => return,
                };
                while shared.epoch.load(Ordering::Acquire) == seen
                    && !shared.closed.load(Ordering::Acquire)
                {
                    st = match shared.cv.wait(st) {
                        Ok(st) => st,
                        Err(_) => return,
                    };
                }
                break;
            }
        }
        seen = shared.epoch.load(Ordering::Acquire);
        let bptr = shared.batch_ptr.load(Ordering::Acquire);
        if bptr.is_null() {
            // 不应发生：host 在清指针前等本 worker `done+1`。
            shared.done.fetch_add(1, Ordering::AcqRel);
            continue;
        }
        // SAFETY: host 等待 `done == n + threads` 后才清 batch_ptr/归还借用。
        let batch: &RowBatch = unsafe { &*bptr };
        loop {
            let idx = shared.next.fetch_add(1, Ordering::Relaxed);
            if idx >= batch.tasks.len() {
                break;
            }
            let task = batch.tasks[idx];
            let res = catch_unwind(AssertUnwindSafe(|| run_task(batch, &task)))
                .unwrap_or_else(|_| Err("CpuRowPool: worker panic（已捕获）".to_string()));
            if let Err(e) = res {
                shared.record_error(e);
            }
            note_flow_done(batch, &task);
            shared.done.fetch_add(1, Ordering::AcqRel);
        }
        // 离场计数（让 host 知道本 worker 不再碰 batch）。
        shared.done.fetch_add(1, Ordering::AcqRel);
    }
}

fn run_task(batch: &RowBatch, t: &RowTask) -> Result<(), String> {
    let span = t.r1 - t.r0;
    let slots = batch
        .slots
        .get(t.slot0..t.slot0 + t.nslots)
        .ok_or_else(|| format!("CpuRowPool: slot 区间 {}..+{} 越界", t.slot0, t.nslots))?;
    if t.nslots == 0 || t.nslots > 8 {
        return Err(format!("CpuRowPool: nslots={} 必须在 [1,8]", t.nslots));
    }
    if t.phase == 1 && !batch.gu_expect.is_empty() {
        let need = *batch
            .gu_expect
            .get(t.group)
            .ok_or_else(|| format!("CpuRowPool: flow group {} 越界", t.group))?;
        let done = batch
            .gu_done
            .get(t.group)
            .ok_or_else(|| format!("CpuRowPool: flow done group {} 越界", t.group))?;
        let mut spins = 0u32;
        while done.load(Ordering::Acquire) < need {
            spins += 1;
            if spins < 200_000 {
                std::hint::spin_loop();
            } else {
                std::thread::yield_now();
            }
        }
    }
    // **写面交叠检查**（2026-12-18）：一个任务里的多个 slot 共享同一份权重
    // （`gemv_i8_rows_m` 只读），但**写**必须互斥。只检查**本相位真正会写**的段
    // （另一相的字段是 `RowSlot::default()`，拿它比较会误报）。
    for a in 0..slots.len() {
        for b in (a + 1)..slots.len() {
            let (sa, sb) = (&slots[a], &slots[b]);
            if t.phase == 0 {
                for (nm, pa, pb) in [
                    ("g", sa.g, sb.g),
                    ("u", sa.u, sb.u),
                    ("act", sa.act, sb.act),
                ] {
                    if pa == pb {
                        return Err(format!(
                            "CpuRowPool: phase 0 slot {a}/{b} 的 {nm} 缓冲地址相同（{pa:#x}）\
                             ⇒ 并行写会竞争"
                        ));
                    }
                }
            } else if sa.y == sb.y {
                return Err(format!(
                    "CpuRowPool: phase 1 slot {a}/{b} 的 y 缓冲地址相同（{:#x}）⇒ 并行写会竞争",
                    sa.y
                ));
            }
        }
    }
    let group = batch
        .groups
        .get(t.group)
        .ok_or_else(|| format!("CpuRowPool: group {} 越界（groups={}）", t.group, batch.groups.len()))?;
    // SAFETY: host 在 run() 期间保持所有权重/输出/act 缓冲存活；每个任务只写
    // 自己 (expert, 行段, slot) 的地址，任务之间不重叠。
    unsafe {
        let gate = group.gate.expert();
        let up = group.up.expert();
        let down = group.down.expert();
        // 热路径栈数组（nslots≤8）：免掉每 task 2~3 次 Vec 堆分配。
        match t.phase {
            0 => {
                let first = slots[0]
                    .xq
                    .as_ref()
                    .ok_or("CpuRowPool: phase0 某 slot 缺 xq")?
                    .view();
                let mut views_arr = [first; 8];
                let mut gy = [std::ptr::null_mut::<f32>(); 8];
                let mut uy = [std::ptr::null_mut::<f32>(); 8];
                for (i, s) in slots.iter().enumerate() {
                    let xq = s.xq.as_ref().ok_or("CpuRowPool: phase0 某 slot 缺 xq")?;
                    views_arr[i] = xq.view();
                    gy[i] = (s.g as *mut f32).add(t.r0);
                    uy[i] = (s.u as *mut f32).add(t.r0);
                }
                let views = &views_arr[..slots.len()];
                // **m 行共享一次权重读**（2026-12-20 复核后改回 m 核）：同一 task
                // 的 slots 是**同一个专家**的 m 个激活行 ⇒ `gemv_i8_rows_m` 一次
                // 解码的权重喂 m 个点积，每 32 B 权重只解码一遍；dot8×m 要解 m 遍。
                // 2026-12-19 曾判「chunk 32 行权重留在 L1，逐行 dot8 重读更省」
                // （记 16 vs 72 GB/s）—— 那次 m 核输在 `na` 是运行时变量：act 循环
                // 展不开、`acc[2][5]` 落在栈上，每 (行·激活·组) 多 5 条存取。
                // 改成 na/nrows 常量分派（见 `cpu_avx2.c::rows2_acts_n`）后同窗口
                // 复核 th=20：一层 p0+p1 **215~224 µs（30 GB/s 聚合）** vs dot8×m
                // 325 µs（19 GB/s）⇒ 用 m 核。
                // 前置：`rows_m` 要求 r0 为偶（`CHUNK_GU=32` / `CHUNK_D=128` 都满足；
                // 越界几何由 C 核响亮拒，不静默退化）。
                gate.gemv_i8_rows_m(views, t.r0, t.r1, &gy[..slots.len()])?;
                up.gemv_i8_rows_m(views, t.r0, t.r1, &uy[..slots.len()])?;
                // act = silu(g)·u + 本行本 32 列组的 int8 量化
                for s in slots {
                    let g = std::slice::from_raw_parts(s.g as *const f32, t.r1);
                    let u = std::slice::from_raw_parts(s.u as *const f32, t.r1);
                    let act = std::slice::from_raw_parts_mut((s.act as *mut f32).add(t.r0), span);
                    for i in 0..span {
                        let gi = g[t.r0 + i];
                        act[i] = (gi / (1.0f32 + (-gi).exp())) * u[t.r0 + i];
                    }
                    if let Some(qa) = s.qa {
                        quantize_group(qa, t.r0 / 32, act)?;
                    }
                }
            }
            1 => {
                let first = slots[0]
                    .qa
                    .as_ref()
                    .ok_or("CpuRowPool: phase1 某 slot 缺 qa")?
                    .view();
                let mut views_arr = [first; 8];
                let mut yy = [std::ptr::null_mut::<f32>(); 8];
                for (i, s) in slots.iter().enumerate() {
                    let qa = s.qa.as_ref().ok_or("CpuRowPool: phase1 某 slot 缺 qa")?;
                    views_arr[i] = qa.view();
                    yy[i] = (s.y as *mut f32).add(t.r0);
                }
                // 同 phase 0：m 行共享一次权重读（r0 偶，见上）。
                down.gemv_i8_rows_m(&views_arr[..slots.len()], t.r0, t.r1, &yy[..slots.len()])?;
            }
            p => return Err(format!("CpuRowPool: 非法 phase {p}")),
        }
    }
    Ok(())
}

/// 把一个 32 元素的 act 段量化进 `QuantAct` 的第 `g` 组。
///
/// **与 `QuantAct::quantize` 逐式一致**（amax → scale=max(amax/127,1e-6) →
/// inv=127/amax → 半值远离零 → clamp → group_sum），只是作用在 32 列组上，
/// 由 phase 0 的 worker 顺手做（Strata 把这段折进 gate/up 相，见 `--stats`）。
#[inline]
unsafe fn quantize_group(qa: QaDesc, g: usize, act: &[f32]) -> Result<(), String> {
    // **必须正好一个 32 列组**（2026-12-18 复核）：本函数按 4-bit 组号 `g` 写
    // `qa.x[g*32 .. g*32+32]`、`scale[g]`、`group_sum[g]`。若调用方给的行段不是
    // 32（例如有人把 CHUNK_GU 改成 64），就会**越界写进下一个组**——而多个 worker
    // 并行时那是另一个任务的缓冲 ⇒ 数据竞争。
    if act.len() != 32 {
        return Err(format!(
            "quantize_group: 行段 {} ≠ 32（一任务 = 一组；CHUNK_GU 必须 = 32）",
            act.len()
        ));
    }
    let (xp, sp, sump) = (qa.x, qa.scale, qa.group_sum);
    let mut amax = 0.0f32;
    for &v in act {
        amax = amax.max(v.abs());
    }
    let scale = (amax / 127.0).max(1e-6);
    let inv = if amax > 0.0 { 127.0 / amax } else { 0.0 };
    let mut sum = 0i32;
    for (j, &v) in act.iter().enumerate() {
        let y = v * inv;
        let q = ((y + 0.5f32.copysign(y)) as i32).clamp(-127, 127) as i8;
        *(xp as *mut i8).add(g * 32 + j) = q;
        sum += q as i32;
    }
    *(sp as *mut f32).add(g) = scale;
    *(sump as *mut i32).add(g) = sum;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layers::qwen4::moe::paged_cpu::{AwqExpert, QuantAct};

    fn nibbles(n: usize, seed: usize) -> Vec<u8> {
        (0..n)
            .map(|i| (((i * 7 + seed * 13) % 16) | (((i * 5 + seed * 3 + 1) % 16) << 4)) as u8)
            .collect()
    }
    fn bf16s(v: &[f32]) -> Vec<u16> {
        v.iter().map(|x| (x.to_bits() >> 16) as u16).collect()
    }
    fn zpw(rows: usize, groups: usize, seed: usize) -> Vec<u32> {
        let mut out = vec![0u32; (rows / 8) * groups];
        for (w, slot) in out.iter_mut().enumerate() {
            let mut v = 0u32;
            for j in 0..8 {
                v |= (((w * 3 + j * 5 + seed) % 16) as u32) << (4 * j);
            }
            *slot = v;
        }
        out
    }

    /// **并行写面门 + 竞态压测**（2026-12-18）。
    ///
    /// 一批任务 = 一个 expert × 4 行激活 × 2 个行段：任务之间**共享同一份权重
    /// 与同一批激活（只读）**，各自只写自己的 g/u/act/qa 与 y 段。跑 40 轮，
    /// 每轮与"单线程顺序跑同一批任务"逐位对拍 —— 任何写面交叠都会在这里爆。
    #[test]
    fn pool_m_row_sharing_matches_serial() {
        let (hidden, inter) = (256usize, 64usize); // 64 = 2×32 组
        let (gw, gs, gz) = (
            nibbles(inter * hidden / 2, 1),
            bf16s(&vec![0.01f32; inter * (hidden / 32)]),
            zpw(inter, hidden / 32, 1),
        );
        let (uw, us, uz) = (
            nibbles(inter * hidden / 2, 2),
            bf16s(&vec![0.011f32; inter * (hidden / 32)]),
            zpw(inter, hidden / 32, 2),
        );
        let (dw, ds, dz) = (
            nibbles(hidden * inter / 2, 3),
            bf16s(&vec![0.012f32; hidden * (inter / 32)]),
            zpw(hidden, inter / 32, 3),
        );
        let gate = AwqExpert {
            w: &gw,
            scale: &gs,
            zp: &gz,
            rows: inter,
            cols: hidden,
        };
        let up = AwqExpert {
            w: &uw,
            scale: &us,
            zp: &uz,
            rows: inter,
            cols: hidden,
        };
        let down = AwqExpert {
            w: &dw,
            scale: &ds,
            zp: &dz,
            rows: hidden,
            cols: inter,
        };
        let (gd, ud, dd) = (
            ExpertDesc::new(&gate),
            ExpertDesc::new(&up),
            ExpertDesc::new(&down),
        );
        let groups = vec![ExpertMlpDesc { gate: gd, up: ud, down: dd }];

        // 4 行激活（一个 expert × 4 个 token 行）
        let xq: Vec<QuantAct> = (0..4)
            .map(|r| {
                let x: Vec<f32> = (0..hidden)
                    .map(|i| (((i + r * 11) as f32) * 0.017).sin())
                    .collect();
                QuantAct::quantize(&[x.as_slice()], hidden).expect("xq")
            })
            .collect();
        let qa: Vec<QuantAct> = (0..4)
            .map(|_| QuantAct::zeroed(inter).expect("qa"))
            .collect();

        // 每行四段（g/u/act/y），行与行互不交叠
        let per = 3 * inter + hidden;
        let mut buf = vec![0.0f32; 4 * per];
        let base = buf.as_mut_ptr() as usize;
        let slots: Vec<RowSlot> = (0..4)
            .map(|a| RowSlot {
                xq: Some(xq[a].desc()),
                qa: Some(qa[a].desc()),
                g: base + a * per * 4,
                u: base + (a * per + inter) * 4,
                act: base + (a * per + 2 * inter) * 4,
                y: base + (a * per + 3 * inter) * 4,
            })
            .collect();

        let build = |phase: u8, chunk: usize| -> Vec<RowTask> {
            let rows = if phase == 0 { inter } else { hidden };
            (0..rows)
                .step_by(chunk)
                .map(|r0| RowTask {
                    phase,
                    group: 0,
                    r0,
                    r1: (r0 + chunk).min(rows),
                    slot0: 0,
                    nslots: 4,
                })
                .collect()
        };

        let pool = CpuRowPool::new(4).expect("pool");
        for it in 0..40 {
            let tasks = build(0, 32);
            let batch = Arc::new(RowBatch::new(tasks, slots.clone(), groups.clone()));
            for t in batch.tasks.iter() {
                run_task(&batch, t).expect("serial p0");
            }
            let serial_g: Vec<f32> = buf.clone();
            buf.iter_mut().for_each(|v| *v = 0.0);
            pool.run(&batch).expect("pool p0");
            assert_eq!(buf, serial_g, "轮 {it}: phase0 并行与顺序不逐位一致");

            // phase 1：qa 已由 phase 0 写好；两臂都从**同一空白**起步（phase 1 只写 y 段）
            let tasks = build(1, 128);
            let b1 = Arc::new(RowBatch::new(tasks, slots.clone(), groups.clone()));
            buf.iter_mut().for_each(|v| *v = 0.0);
            for t in b1.tasks.iter() {
                run_task(&b1, t).expect("serial p1");
            }
            let serial_y: Vec<f32> = buf.clone();
            buf.iter_mut().for_each(|v| *v = 0.0);
            pool.run(&b1).expect("pool p1");
            assert_eq!(buf, serial_y, "轮 {it}: phase1 并行与顺序不逐位一致");
            // 下一轮从干净的 g/u/act 起（qa 保留无所谓：phase 0 会重写整组）
            buf.iter_mut().for_each(|v| *v = 0.0);
        }
    }
}
