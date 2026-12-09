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
//! host 在两相之间做 act 量化（一步 barrier 是模型语义，不是实现偷懒）。
//!
//! 安全边界：
//! - task 里的输出地址是 host 在 `run()` 期间保持存活的 `Vec` 裸地址；
//!   worker 只写自己的 `[r0,r1)`，host 等 `done` 后才读；
//! - 权重/act 地址来自 owner 的 pinned host bank 或 host `Vec`，生命周期覆盖
//!   整个 `run()`。

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

use super::paged_cpu::{AwqExpert, QuantAct};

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

/// 一个行段任务。`phase 0` = gate/up，`phase 1` = down。
#[derive(Clone, Copy)]
pub struct RowTask {
    pub phase: u8,
    pub expert: usize,
    pub gate: ExpertDesc,
    pub up: ExpertDesc,
    pub down: ExpertDesc,
    /// 本段在全局输出行里的起点；`g/u/y` 已偏移到该段。
    pub r0: usize,
    pub r1: usize,
    pub g: usize,
    pub u: usize,
    pub y: usize,
}

/// 一相的全部任务 + 该相的激活量化结果。
pub struct RowBatch {
    pub tasks: Vec<RowTask>,
    /// phase 0 的输入激活（一行）。
    pub xq: Option<QuantAct>,
    /// phase 1 的 down 输入，按 expert 索引。
    pub qa: Vec<Option<QuantAct>>,
}

impl RowBatch {
    pub fn new(tasks: Vec<RowTask>) -> Self {
        Self {
            tasks,
            xq: None,
            qa: Vec::new(),
        }
    }
}

const SPIN_LIMIT: u32 = 400_000;

struct State {
    batch: Option<Arc<RowBatch>>,
    error: Option<String>,
}

#[repr(C, align(64))]
struct Shared {
    /// 只保护 `batch` / `active` / `error` 这些生命周期状态。
    /// **热路径的 claim/done 不走 mutex**：23 个 worker 每 task 抢锁会把
    /// 0.2ms 的 CPU 腿拖成调度开销（2026-12-13 实测）。
    state: Mutex<State>,
    cv: Condvar,
    epoch: AtomicU64,
    _pad0: [u8; 56],
    next: AtomicUsize,
    _pad1: [u8; 56],
    done: AtomicUsize,
    /// 已进入当前 batch 的 worker 数；host 必须等它归零才能清 batch
    /// （否则旧 worker 可能在下一相 reset 后仍从旧 batch 领任务）。
    _pad2: [u8; 56],
    active: AtomicUsize,
    closed: AtomicBool,
}

impl Shared {
    fn new() -> Self {
        Self {
            state: Mutex::new(State {
                batch: None,
                error: None,
            }),
            cv: Condvar::new(),
            epoch: AtomicU64::new(0),
            _pad0: [0; 56],
            next: AtomicUsize::new(0),
            _pad1: [0; 56],
            done: AtomicUsize::new(0),
            _pad2: [0; 56],
            active: AtomicUsize::new(0),
            closed: AtomicBool::new(false),
        }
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
        let shared = Arc::new(Shared::new());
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
                    worker(sh)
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

    /// 发布一相并等全部任务完成；`batch` 由 worker 共享到 done 为止。
    pub fn run(&self, batch: Arc<RowBatch>) -> Result<(), String> {
        if batch.tasks.is_empty() {
            return Ok(());
        }
        let n = batch.tasks.len();
        let host_batch = Arc::clone(&batch);
        {
            let mut st = self
                .shared
                .state
                .lock()
                .map_err(|_| "CpuRowPool: state mutex poisoned".to_string())?;
            st.batch = Some(batch);
            st.error = None;
            self.shared.done.store(0, Ordering::Relaxed);
            self.shared.next.store(0, Ordering::Relaxed);
            self.shared.epoch.fetch_add(1, Ordering::Release);
            self.shared.cv.notify_all();
        }

        // **host 也 drain**（Strata/Basalt 同律）：dispatcher 不再空转一个核，
        // 而是和 worker 一起 claim；23 workers + host = 24 核全用上。
        loop {
            let idx = self.shared.next.fetch_add(1, Ordering::Relaxed);
            if idx >= n {
                break;
            }
            let task = host_batch.tasks[idx];
            let res = catch_unwind(AssertUnwindSafe(|| run_task(&host_batch, &task)))
                .unwrap_or_else(|_| Err("CpuRowPool: host panic（已捕获）".to_string()));
            if let Err(e) = res {
                if let Ok(mut st) = self.shared.state.lock() {
                    if st.error.is_none() {
                        st.error = Some(e);
                    }
                }
            }
            self.shared.done.fetch_add(1, Ordering::AcqRel);
        }

        // host 领完后只读两个 atomic；超过 ~0.2ms 仍未完成才让出/睡眠。
        let mut spins = 0u32;
        while self.shared.done.load(Ordering::Acquire) < n
            || self.shared.active.load(Ordering::Acquire) != 0
        {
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
        let mut st = self
            .shared
            .state
            .lock()
            .map_err(|_| "CpuRowPool: state mutex poisoned".to_string())?;
        let err = st.error.take();
        st.batch = None;
        drop(st);
        match err {
            Some(e) => Err(e),
            None => Ok(()),
        }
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

fn worker(shared: Arc<Shared>) {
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
        let batch = {
            let mut st = match shared.state.lock() {
                Ok(st) => st,
                Err(_) => return,
            };
            let b = match &st.batch {
                Some(b) => Arc::clone(b),
                None => continue,
            };
            shared.active.fetch_add(1, Ordering::AcqRel);
            b
        };
        loop {
            let idx = shared.next.fetch_add(1, Ordering::Relaxed);
            if idx >= batch.tasks.len() {
                break;
            }
            let task = batch.tasks[idx];
            let res = catch_unwind(AssertUnwindSafe(|| run_task(&batch, &task)))
                .unwrap_or_else(|_| Err("CpuRowPool: worker panic（已捕获）".to_string()));
            if let Err(e) = res {
                if let Ok(mut st) = shared.state.lock() {
                    if st.error.is_none() {
                        st.error = Some(e);
                    }
                }
            }
            let done = shared.done.fetch_add(1, Ordering::AcqRel) + 1;
            if done >= batch.tasks.len() {
                shared.cv.notify_all();
            }
        }
        // claim loop 退出（没有任务可领）=> 本 worker 不再触碰本 batch。
        shared.active.fetch_sub(1, Ordering::AcqRel);
    }
}

fn run_task(batch: &RowBatch, t: &RowTask) -> Result<(), String> {
    // SAFETY: host 在 run() 期间保持所有权重/输出/act 缓冲存活，worker 只写
    // 自己任务声明的 [r0,r1) 段；不同任务的行段不重叠。
    unsafe {
        let gate = t.gate.expert();
        let up = t.up.expert();
        let down = t.down.expert();
        match t.phase {
            0 => {
                let xq = batch
                    .xq
                    .as_ref()
                    .ok_or_else(|| "CpuRowPool: phase0 缺 xq".to_string())?;
                let g = std::slice::from_raw_parts_mut(t.g as *mut f32, t.r1 - t.r0);
                let u = std::slice::from_raw_parts_mut(t.u as *mut f32, t.r1 - t.r0);
                gate.gemv_i8_rows_into(xq, 0, t.r0, t.r1, g)?;
                up.gemv_i8_rows_into(xq, 0, t.r0, t.r1, u)?;
            }
            1 => {
                let qa = batch
                    .qa
                    .get(t.expert)
                    .and_then(|q| q.as_ref())
                    .ok_or_else(|| format!("CpuRowPool: expert {} 缺 qa", t.expert))?;
                let y = std::slice::from_raw_parts_mut(t.y as *mut f32, t.r1 - t.r0);
                down.gemv_i8_rows_into(qa, 0, t.r0, t.r1, y)?;
            }
            p => return Err(format!("CpuRowPool: 非法 phase {p}")),
        }
    }
    Ok(())
}
