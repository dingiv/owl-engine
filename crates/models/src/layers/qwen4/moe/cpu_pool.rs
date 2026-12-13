//! **CPU expert pool**（P0；2026-12-08）。
//!
//! 学 SGLang/KTransformers 的 `submit → GPU 并行 → sync → add`，但 owl 的
//! CPU 腿自己管线程：**一个物理核一个 worker，一个 worker 一次只算一个
//! expert**。这样多个 expert 才能真正并行，而不是一个 expert 用 Rayon 铺满
//! 48 个逻辑核、把别的 expert 挤死。
//!
//! **临时落位**：pool 调度最终随 CPU 腿下沉到 engine / CPU backend；当前开发阶段
//! 先留在 models，API 不依赖 GPU/TensorOps。
//!
//! 边界：
//! - 只做 CPU 计算与结果回收；不碰 GPU、不碰 TensorOps、不做路由决策；
//! - 权重来自 [`AwqHostPtrs`]（pinned host bank 的只读视图），不复制权重；
//! - 结果是 `[rows, hidden]` f32，按提交顺序返回；合并/转 f16 由调用方做。
//!
//! P0 的同步协议故意简单：`submit` 后 host 线程去发 GPU 活，GPU 完成后
//! `wait` 等全部完成。P1 再按 SGLang 的 layer 内顺序接线。

use std::collections::VecDeque;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};

use super::paged_cpu::{awq_expert_forward_i8_serial, awq_expert_forward_serial, AwqHostPtrs};

/// CPU 专家的数值路径。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CpuExpertMath {
    /// AVX2 f32（严格口径，~11 GFLOPS/核）
    F32,
    /// AVX2 per-group int8（~21 GFLOPS/核，相对误差 ~0.6%）
    I8,
}

/// 一个 CPU expert 任务（一个 expert 可覆盖多行 token）。
pub struct CpuJob {
    pub layer: usize,
    pub expert: usize,
    pub ptrs: AwqHostPtrs,
    /// 本层激活的扁平 `[tokens, hidden]` f32（pool 内共享只读）。
    pub xs: Arc<Vec<f32>>,
    /// 本 expert 命中的 token 行号（升序；同一 expert 的多行合并成一个 job）。
    pub token_rows: Vec<usize>,
}

impl CpuJob {
    pub fn new(
        layer: usize,
        expert: usize,
        ptrs: AwqHostPtrs,
        xs: Arc<Vec<f32>>,
        token_rows: Vec<usize>,
    ) -> Result<Self, String> {
        if token_rows.is_empty() {
            return Err(format!(
                "CpuJob: layer {layer} expert {expert} 的 token_rows 为空"
            ));
        }
        if expert >= ptrs.experts {
            return Err(format!(
                "CpuJob: layer {layer} expert {expert} 越界（experts={}）",
                ptrs.experts
            ));
        }
        let hidden = ptrs.hidden;
        if hidden == 0 || !xs.len().is_multiple_of(hidden) {
            return Err(format!(
                "CpuJob: xs.len()={} 不是 hidden={hidden} 的整倍",
                xs.len()
            ));
        }
        let tokens = xs.len() / hidden;
        if let Some(&bad) = token_rows.iter().find(|&&r| r >= tokens) {
            return Err(format!("CpuJob: token row {bad} 越界（tokens={tokens}）"));
        }
        Ok(Self {
            layer,
            expert,
            ptrs,
            xs,
            token_rows,
        })
    }
}

/// 一个 CPU expert 的完成结果。
pub struct CpuDone {
    pub layer: usize,
    pub expert: usize,
    pub token_rows: Vec<usize>,
    /// `[token_rows.len(), hidden]` f32，行序 = `token_rows`。
    pub out: Vec<f32>,
}

struct Shared {
    state: Mutex<State>,
    work: Condvar,
    done: Condvar,
    closed: AtomicBool,
}

struct State {
    queue: VecDeque<(u64, CpuJob)>,
    /// 下标 = 提交序号；`Some` 才表示完成（P0 用序号回收，避免结果乱序）。
    results: Vec<Option<Result<CpuDone, String>>>,
    submitted: u64,
    completed: u64,
    busy: bool,
}

/// **一层的 CPU share 绑定**（P2）：pool + host 权重 + GPU/CPU 分界。
///
/// 挂在 `PagedExpertLayer` 上；`routed_forward_paged` 看到 `Some` 就插入
/// `CpuShareSubmit` / `CpuShareFinish` host-op（图捕获档必须关）。
#[derive(Clone)]
pub struct CpuShareLayer {
    pub layer: usize,
    pub pool: Arc<CpuPool>,
    pub ptrs: AwqHostPtrs,
    /// 前 N 个 expert 在 GPU 子 bank；其余可由 CPU 计算。
    pub gpu_experts: usize,
    /// 每 token 最多推几个 expert 给 CPU；最后一层应为 0。
    pub max_deferred: usize,
    /// TP rank；只有 0 计算 CPU。
    pub tp_rank: usize,
}

impl std::fmt::Debug for CpuShareLayer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CpuShareLayer")
            .field("layer", &self.layer)
            .field("gpu_experts", &self.gpu_experts)
            .field("max_deferred", &self.max_deferred)
            .field("tp_rank", &self.tp_rank)
            .field("threads", &self.pool.threads())
            .field("math", &self.pool.math())
            .finish()
    }
}

impl CpuShareLayer {
    pub fn new(
        layer: usize,
        pool: Arc<CpuPool>,
        ptrs: AwqHostPtrs,
        gpu_experts: usize,
        max_deferred: usize,
        tp_rank: usize,
    ) -> Result<Self, String> {
        if gpu_experts == 0 || gpu_experts >= ptrs.experts {
            return Err(format!(
                "CpuShareLayer: gpu_experts={gpu_experts} 必须在 [1, {})",
                ptrs.experts
            ));
        }
        Ok(Self {
            layer,
            pool,
            ptrs,
            gpu_experts,
            max_deferred,
            tp_rank,
        })
    }
}

/// 固定 worker 数的 CPU expert pool。
pub struct CpuPool {
    shared: Arc<Shared>,
    /// **lazy**：T=1 的 cpu_bridge 只用 CpuRowPool，不该在这里白建一组
    /// 常驻 worker（EPYC 上 23 个空闲线程会挤占行池的物理核）。
    handles: Mutex<Option<Vec<std::thread::JoinHandle<()>>>>,
    threads: usize,
    math: CpuExpertMath,
}

impl CpuPool {
    /// 建 `threads` 个常驻 worker。`threads = 0` / 过大都**响亮拒绝**。
    ///
    /// 调用方负责给物理核数（Qwen4 4080 档建议 23：24 物理核留 1 个给
    /// host/GPU 发射）。
    pub fn new(threads: usize) -> Result<Self, String> {
        Self::new_with_math(threads, CpuExpertMath::F32)
    }

    /// 建 pool 并指定 CPU 数值路径（F32 / I8）。
    pub fn new_with_math(threads: usize, math: CpuExpertMath) -> Result<Self, String> {
        if threads == 0 || threads > 256 {
            return Err(format!("CpuPool: threads={threads} 必须在 [1,256]"));
        }
        let shared = Arc::new(Shared {
            state: Mutex::new(State {
                queue: VecDeque::new(),
                results: Vec::new(),
                submitted: 0,
                completed: 0,
                busy: false,
            }),
            work: Condvar::new(),
            done: Condvar::new(),
            closed: AtomicBool::new(false),
        });
        Ok(Self {
            shared,
            handles: Mutex::new(None),
            threads,
            math,
        })
    }

    /// 第一次真正提交时才建 worker；T=1 桥永远不提交，因此零空闲线程。
    fn ensure_started(&self) -> Result<(), String> {
        let mut guard = self
            .handles
            .lock()
            .map_err(|_| "CpuPool: handles mutex poisoned".to_string())?;
        if guard.is_some() {
            return Ok(());
        }
        let mut handles = Vec::with_capacity(self.threads);
        for i in 0..self.threads {
            let sh = Arc::clone(&self.shared);
            let math = self.math;
            match std::thread::Builder::new()
                .name(format!("owl-cpu-moe-{i}"))
                .spawn(move || worker(sh, math))
            {
                Ok(h) => handles.push(h),
                Err(e) => {
                    self.shared.closed.store(true, Ordering::SeqCst);
                    self.shared.work.notify_all();
                    for h in handles {
                        let _ = h.join();
                    }
                    return Err(format!("CpuPool: 启动 worker {i} 失败: {e}"));
                }
            }
        }
        *guard = Some(handles);
        Ok(())
    }

    pub fn threads(&self) -> usize {
        self.threads
    }

    pub fn math(&self) -> CpuExpertMath {
        self.math
    }

    /// 提交一批任务，**非阻塞**。任务按 `jobs` 顺序编号，`wait` 按同序返回。
    ///
    /// 同一 pool 一次只能有一批在飞（host 线程逐层 submit/wait）；重复
    /// submit 会响亮拒绝，而不是静默覆盖上一批结果。
    pub fn submit(&self, jobs: Vec<CpuJob>) -> Result<(), String> {
        if jobs.is_empty() {
            return Ok(());
        }
        self.ensure_started()?;
        let mut st = self
            .shared
            .state
            .lock()
            .map_err(|_| "CpuPool: state mutex poisoned".to_string())?;
        if st.busy || st.submitted != 0 {
            return Err("CpuPool: 上一批尚未 wait()，拒绝重复 submit".into());
        }
        if self.shared.closed.load(Ordering::SeqCst) {
            return Err("CpuPool: 已关闭".into());
        }
        let n = jobs.len();
        st.results.clear();
        st.results = (0..n).map(|_| None).collect();
        for (i, job) in jobs.into_iter().enumerate() {
            st.queue.push_back((i as u64, job));
        }
        st.submitted = n as u64;
        st.busy = true;
        drop(st);
        self.shared.work.notify_all();
        Ok(())
    }

    /// 等本批全部完成并取回结果（按 submit 顺序）。
    ///
    /// 没有在飞批次时返回空；worker 内部 panic 以 `Err` 上抛，不吞掉。
    pub fn wait(&self) -> Result<Vec<CpuDone>, String> {
        let mut st = self
            .shared
            .state
            .lock()
            .map_err(|_| "CpuPool: state mutex poisoned".to_string())?;
        while st.completed < st.submitted {
            st = self
                .shared
                .done
                .wait(st)
                .map_err(|_| "CpuPool: done mutex poisoned".to_string())?;
        }
        if st.submitted == 0 {
            return Ok(Vec::new());
        }
        let n = st.submitted as usize;
        let mut out = Vec::with_capacity(n);
        let mut first_err: Option<String> = None;
        for (i, slot) in std::mem::take(&mut st.results).into_iter().enumerate() {
            match slot {
                Some(Ok(done)) => out.push(done),
                Some(Err(e)) => {
                    if first_err.is_none() {
                        first_err = Some(format!("CpuPool: job {i} 失败: {e}"));
                    }
                }
                None => {
                    if first_err.is_none() {
                        first_err = Some(format!("CpuPool: job {i} 完成但结果缺失"));
                    }
                }
            }
        }
        st.submitted = 0;
        st.completed = 0;
        st.busy = false;
        drop(st);
        match first_err {
            Some(e) => Err(e),
            None => Ok(out),
        }
    }
}

impl Drop for CpuPool {
    fn drop(&mut self) {
        self.shared.closed.store(true, Ordering::SeqCst);
        self.shared.work.notify_all();
        let handles = self
            .handles
            .lock()
            .ok()
            .and_then(|mut g| g.take())
            .unwrap_or_default();
        for h in handles {
            let _ = h.join();
        }
    }
}

fn worker(shared: Arc<Shared>, math: CpuExpertMath) {
    loop {
        let item = {
            let mut st = match shared.state.lock() {
                Ok(st) => st,
                Err(_) => return,
            };
            while st.queue.is_empty() && !shared.closed.load(Ordering::SeqCst) {
                st = match shared.work.wait(st) {
                    Ok(st) => st,
                    Err(_) => return,
                };
            }
            if shared.closed.load(Ordering::SeqCst) && st.queue.is_empty() {
                return;
            }
            st.queue.pop_front()
        };
        let Some((seq, job)) = item else {
            return;
        };
        let res = catch_unwind(AssertUnwindSafe(|| run_job(job, math)))
            .unwrap_or_else(|_| Err("worker panic（已捕获；不拖死 wait）".to_string()));
        let mut st = match shared.state.lock() {
            Ok(st) => st,
            Err(_) => return,
        };
        // 结构上不可失败：submit 已按 seq 扩到 jobs.len()，worker 只取自己 seq。
        if let Some(slot) = st.results.get_mut(seq as usize) {
            *slot = Some(res);
        }
        st.completed += 1;
        drop(st);
        shared.done.notify_all();
    }
}

fn run_job(job: CpuJob, math: CpuExpertMath) -> Result<CpuDone, String> {
    let hidden = job.ptrs.hidden;
    let views: Vec<&[f32]> = job
        .token_rows
        .iter()
        .map(|&r| {
            let base = r * hidden;
            &job.xs[base..base + hidden]
        })
        .collect();
    let (gate, up, down) = job.ptrs.expert_mlp(job.expert)?;
    let rows = match math {
        CpuExpertMath::F32 => awq_expert_forward_serial(gate, up, down, &views)?,
        CpuExpertMath::I8 => awq_expert_forward_i8_serial(gate, up, down, &views)?,
    };
    let mut out = Vec::with_capacity(job.token_rows.len() * hidden);
    for row in rows {
        if row.len() != hidden {
            return Err(format!(
                "CpuPool: expert {} 输出行宽 {} ≠ hidden {hidden}",
                job.expert,
                row.len()
            ));
        }
        out.extend_from_slice(&row);
    }
    Ok(CpuDone {
        layer: job.layer,
        expert: job.expert,
        token_rows: job.token_rows,
        out,
    })
}
