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

use std::collections::BTreeMap;
use std::sync::atomic::{fence, AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Weak};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use super::cpu_pool::{CpuJob, CpuPool};
use super::cpu_row_pool::{CpuRowPool, ExpertDesc, RowBatch, RowTask};
use super::paged_cpu::{AwqExpert, AwqHostPtrs, QuantAct};
use crate::TensorOps;

/// 一套 captured graph 最多覆盖的 token 行数（decode + DFlash verify）。
pub const CPU_BRIDGE_MAX_T: usize = 16;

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
}

impl CpuBridgeLayer {
    /// 消费本轮请求；成功返回本轮序号，失败上抛（由 dispatcher 落日志 + 解锁图）。
    fn consume(&self, pool: &CpuPool, row_pool: &CpuRowPool) -> Result<u32, String> {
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
        if n == 0 || n > self.max_entries || !n.is_multiple_of(self.top_k) {
            return Err(format!(
                "CPU bridge 层 {}: n={n} 非法（top_k={}, max_entries={}）",
                self.layer, self.top_k, self.max_entries
            ));
        }
        let t = n / self.top_k;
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

        let x = unsafe {
            std::slice::from_raw_parts(self.host_x as *const f32, self.max_t * self.hidden)
        }
        .to_vec();

        let mut by_expert: BTreeMap<usize, Vec<(usize, usize)>> = BTreeMap::new();
        for i in 0..n {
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
            if cpu_w[i] != 0.0 {
                by_expert.entry(e).or_default().push((i, row));
            }
        }

        if by_expert.is_empty() {
            return Ok(target);
        }

        // **EPYC T=1 fast path**（2026-12-13）：一个 expert 的所有 gate/up 行
        // 按 `CHUNK` 切给 Rayon pool，所有 worker 同时读权重；act 量化后
        // down 行再切一次。对标 Strata 的 `run_split`（行并行，不是
        // “一个 worker 一个 expert”）。T>1 暂保留整 expert 路径。
        if t == 1 {
            return self.consume_t1(row_pool, target, n, &by_expert, &x, &experts, &rows);
        }

        let x_arc = Arc::new(x);
        let mut slots: Vec<Vec<(usize, usize)>> = Vec::with_capacity(by_expert.len());
        let mut jobs = Vec::with_capacity(by_expert.len());
        for (expert, entries) in by_expert {
            let token_rows: Vec<usize> = entries.iter().map(|&(_, row)| row).collect();
            slots.push(entries);
            jobs.push(
                CpuJob::new(
                    self.layer,
                    expert,
                    self.ptrs,
                    Arc::clone(&x_arc),
                    token_rows,
                )
                .map_err(|e| format!("CPU bridge 层 {}: {e}", self.layer))?,
            );
        }
        pool.submit(jobs)
            .map_err(|e| format!("CPU bridge 层 {}: {e}", self.layer))?;
        let out = pool
            .wait()
            .map_err(|e| format!("CPU bridge 层 {}: {e}", self.layer))?;
        if out.len() != slots.len() {
            return Err(format!(
                "CPU bridge 层 {}: pool 返回 {} 个 job，提交 {} 个",
                self.layer,
                out.len(),
                slots.len()
            ));
        }

        // parts 是 CPU 未加权输出；combine 核再乘 host_weight。
        let parts =
            unsafe { std::slice::from_raw_parts_mut(self.host_parts as *mut f32, n * self.hidden) };
        for (done_job, entries) in out.iter().zip(slots.iter()) {
            if done_job.layer != self.layer || done_job.token_rows.len() != entries.len() {
                return Err(format!(
                    "CPU bridge 层 {}: job 回包不匹配（layer={}, rows={}, entries={}）",
                    self.layer,
                    done_job.layer,
                    done_job.token_rows.len(),
                    entries.len()
                ));
            }
            if done_job.out.len() != entries.len() * self.hidden {
                return Err(format!(
                    "CPU bridge 层 {}: expert {} 输出 {} 个 f32，期望 {}×{}",
                    self.layer,
                    done_job.expert,
                    done_job.out.len(),
                    entries.len(),
                    self.hidden
                ));
            }
            for (((slot, row), job_row), chunk) in entries
                .iter()
                .zip(done_job.token_rows.iter())
                .zip(done_job.out.chunks_exact(self.hidden))
            {
                if row != job_row {
                    return Err(format!(
                        "CPU bridge 层 {}: job 行序 {} ≠ 提交行 {}",
                        self.layer, job_row, row
                    ));
                }
                let base = *slot * self.hidden;
                parts[base..base + self.hidden].copy_from_slice(chunk);
            }
        }

        fence(Ordering::Release);
        Ok(target)
    }
}

impl CpuBridgeLayer {
    /// T=1 行并行 fast path。`by_expert` 的每个 expert 在本轮只有一个 entry
    /// （top-k 每 token 不重复）。
    fn consume_t1(
        &self,
        row_pool: &CpuRowPool,
        target: u32,
        n: usize,
        by_expert: &BTreeMap<usize, Vec<(usize, usize)>>,
        x: &[f32],
        experts: &[u32],
        rows: &[u32],
    ) -> Result<u32, String> {
        struct Work<'a> {
            entry: usize,
            gate: AwqExpert<'a>,
            up: AwqExpert<'a>,
            down: AwqExpert<'a>,
            g: Vec<f32>,
            u: Vec<f32>,
            act: Vec<f32>,
            qa: Option<QuantAct>,
            y: Vec<f32>,
        }

        let h = self.hidden;
        let inter = self.ptrs.intermediate;
        let xq = QuantAct::quantize(&[&x[0..h]], h)?;
        let mut works: Vec<Work<'_>> = Vec::with_capacity(by_expert.len());
        for (&expert, entries) in by_expert {
            if entries.len() != 1 {
                return Err(format!(
                    "CPU bridge 层 {}: T=1 下 expert {expert} 有 {} 个 entry",
                    self.layer,
                    entries.len()
                ));
            }
            let (entry, row) = entries[0];
            if row != 0 || experts[entry] as usize != expert || rows[entry] as usize != row {
                return Err(format!(
                    "CPU bridge 层 {}: entry {entry} 的 expert/row 账不一致",
                    self.layer
                ));
            }
            let (gate, up, down) = self
                .ptrs
                .expert_mlp(expert)
                .map_err(|e| format!("CPU bridge 层 {}: {e}", self.layer))?;
            works.push(Work {
                entry,
                gate,
                up,
                down,
                g: vec![0.0f32; inter],
                u: vec![0.0f32; inter],
                act: vec![0.0f32; inter],
                qa: None,
                y: vec![0.0f32; h],
            });
        }

        const CHUNK_GU: usize = 32;
        const CHUNK_D: usize = 128;

        // phase 0: gate/up 行段，全部 worker 直接吃 C AVX2 核。
        let mut tasks = Vec::new();
        for (wi, w) in works.iter_mut().enumerate() {
            let gate = ExpertDesc::new(&w.gate);
            let up = ExpertDesc::new(&w.up);
            let down = ExpertDesc::new(&w.down);
            for r0 in (0..inter).step_by(CHUNK_GU) {
                let r1 = (r0 + CHUNK_GU).min(inter);
                tasks.push(RowTask {
                    phase: 0,
                    expert: wi,
                    gate,
                    up,
                    down,
                    r0,
                    r1,
                    g: unsafe { w.g.as_mut_ptr().add(r0) } as usize,
                    u: unsafe { w.u.as_mut_ptr().add(r0) } as usize,
                    y: 0,
                });
            }
        }
        let mut b0 = RowBatch::new(tasks);
        b0.xq = Some(xq);
        row_pool.run(Arc::new(b0))?;

        // act = silu(g)*u，并按 32 列一组量化。
        let mut qa = Vec::with_capacity(works.len());
        for w in works.iter_mut() {
            for r in 0..inter {
                let gi = w.g[r];
                w.act[r] = (gi / (1.0f32 + (-gi).exp())) * w.u[r];
            }
            qa.push(Some(QuantAct::quantize(&[w.act.as_slice()], inter)?));
        }

        // phase 1: down 行段。
        let mut tasks = Vec::new();
        for (wi, w) in works.iter_mut().enumerate() {
            let gate = ExpertDesc::new(&w.gate);
            let up = ExpertDesc::new(&w.up);
            let down = ExpertDesc::new(&w.down);
            for r0 in (0..h).step_by(CHUNK_D) {
                let r1 = (r0 + CHUNK_D).min(h);
                tasks.push(RowTask {
                    phase: 1,
                    expert: wi,
                    gate,
                    up,
                    down,
                    r0,
                    r1,
                    g: 0,
                    u: 0,
                    y: unsafe { w.y.as_mut_ptr().add(r0) } as usize,
                });
            }
        }
        let mut b1 = RowBatch::new(tasks);
        b1.qa = qa;
        row_pool.run(Arc::new(b1))?;

        let parts =
            unsafe { std::slice::from_raw_parts_mut(self.host_parts as *mut f32, n * self.hidden) };
        for w in works {
            let base = w.entry * h;
            parts[base..base + h].copy_from_slice(&w.y);
        }
        fence(Ordering::Release);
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
    pool: Arc<CpuPool>,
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
        let shared = Arc::new(Self {
            layers: layers.clone(),
            pool,
            row_pool,
            closed: Arc::clone(&closed),
            handle: Mutex::new(None),
        });
        let worker_shared = Arc::downgrade(&shared);
        let handle = std::thread::Builder::new()
            .name("owl-cpu-bridge".into())
            .spawn(move || dispatch(worker_shared))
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
            let t0 = Instant::now();
            match layer.consume(&shared.pool, &shared.row_pool) {
                Ok(seq) => {
                    let ns = t0.elapsed().as_nanos() as u64;
                    let n = layer.stat_n.fetch_add(1, Ordering::Relaxed) + 1;
                    layer.stat_ns.fetch_add(ns, Ordering::Relaxed);
                    layer.stat_max_ns.fetch_max(ns, Ordering::Relaxed);
                    if n % 32 == 0 {
                        let total = layer.stat_ns.load(Ordering::Relaxed);
                        owl_shared::log_info!(
                            "cpu-bridge",
                            "layer {} consume n={} avg={:.3}ms max={:.3}ms",
                            layer.layer,
                            n,
                            total as f64 / n as f64 / 1e6,
                            layer.stat_max_ns.load(Ordering::Relaxed) as f64 / 1e6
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
