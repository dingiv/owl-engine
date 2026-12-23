//! **MoE 控制面：生产几何 + 空核地板（2026-12-13 夜，③ 开工第一条）**
//!
//! 要回答的唯一问题：**这 ~5.4 µs/发 里，多少是"发射/节点地板"，多少是真工作？**
//! 只有地板占比小，"少发"才是对的轴；否则该换轴（少字节 / 少串行轮次）。
//!
//! 为什么必须两口径（本轮两次栽在这上面）：
//! - **host-loop**：每次 `launch` 有 2~3 µs 宿主开销 ⇒ 台子会把"省一发"算成
//!   −3 µs，而图内一个节点只有 ~1 µs（§33 融合核"台子 −45%、图内 +0.095ms"、
//!   §36 两层 top-k"台子 −1 µs、图内 +0.03ms"两次假象都是这来的）。
//! - **in-graph**：与生产同一发射路径（单流捕获 → `cuGraphLaunch`），
//!   `flags = 0`（生产同款；AUTO_FREE_ON_LAUNCH 会加 4.45 ms/launch，见 ffi.rs）。
//!
//! 生产几何（verify 档，d2 MTP ⇒ 3 行）：T=3、E=256、K=8、HID=2048、n=T·K=24，
//! grid/block **逐项照 `driver.rs` 的 pick**（含 `offsets` 是 block=1024 这种细节）。
//!
//! 防 L2 偏置：图内每层用**不同的权重切片**（8 层 × 2 MB > L2 6 MB）——
//! 生产每层的 router bank 地址都不同，重复打同一块会把 router 量成 L2 命中。
//!
//! 跑法：
//! `CUDA_DEVICE_ORDER=PCI_BUS_ID OWL_TEST_DEVICE=1 cargo test --release \
//!    -p owl-kernels --test moe_control_bench -- --nocapture --test-threads=1`

use cudarc::driver::{
    CudaContext, CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg,
};
use std::sync::Arc;
use std::time::Instant;

/// `owl_moe_offsets_f32` 的 `skip` 实参：本台子无哨兵（-1）。
const MINUS1: i32 = -1;

const SRC_SG: &str = include_str!("../cu/elems/router_matmul.cu");
const SRC_TK: &str = include_str!("../cu/elems/moe_router.cu");
const SRC_DP: &str = include_str!("../cu/elems/moe_dispatch.cu");
const SRC_RP: &str = include_str!("../cu/elems/moe_route_plan.cu");

/// 空核（地板基准）+ 两个**候选**核（只测，不接线）。
const SRC_EXTRA: &str = r#"
#include <cuda_fp16.h>

// 空核：body 永不执行（blockIdx.x 上限远小于 0xffffff），但编译器无法静态删除。
extern "C" __global__ void owl_bench_noop(float* __restrict__ p) {
    if (blockIdx.x == 0xffffffu) p[0] = 1.0f;
}

// 候选①：router+sg logits —— **token 进内层**，权重每元素只读一次
// （现役 grid=(cols, T)：每个 token 各扫一遍 2 MB 权重；本核 T=3 只读一遍）。
// 累加序与 `owl_moe_router_sg_f16` 逐 token 相同 ⇒ logits **逐位一致**。
extern "C" __global__ void owl_bench_router_sg_tm_f16(
    const __half* __restrict__ a, const float* __restrict__ w_router,
    const float* __restrict__ w_sg, float* __restrict__ out,
    const int m, const int k, const int e) {
    const int n = e + 1;
    const int lane = (int)(threadIdx.x & 31u);
    const int col = (int)(threadIdx.x >> 5) + (int)blockIdx.x * (int)(blockDim.x >> 5);
    if (col >= n) return;
    const float* brow = (col < e) ? (w_router + (size_t)col * k) : w_sg;
    float acc[8];
    #pragma unroll
    for (int t = 0; t < 8; ++t) acc[t] = 0.0f;
    int p = lane * 4;
    for (; p + 4 <= k; p += 32 * 4) {
        const float4 vb = *reinterpret_cast<const float4*>(brow + p);
        if (m == 3) {
            #pragma unroll
            for (int t = 0; t < 3; ++t) {
                const __half* at = a + (size_t)t * k;
                acc[t] += __half2float(at[p + 0]) * vb.x + __half2float(at[p + 1]) * vb.y
                        + __half2float(at[p + 2]) * vb.z + __half2float(at[p + 3]) * vb.w;
            }
        } else {
            for (int t = 0; t < m; ++t) {
                const __half* at = a + (size_t)t * k;
                acc[t] += __half2float(at[p + 0]) * vb.x + __half2float(at[p + 1]) * vb.y
                        + __half2float(at[p + 2]) * vb.z + __half2float(at[p + 3]) * vb.w;
            }
        }
    }
    for (; p < k; p += 32) {
        const float vb = brow[p];
        for (int t = 0; t < m; ++t) acc[t] += __half2float(a[(size_t)t * k + p]) * vb;
    }
    for (int t = 0; t < m; ++t) {
        float v = acc[t];
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
        if (lane == 0) out[(size_t)t * n + col] = v;
    }
}

// 候选②：combine（k=8 专档）—— 8 条 slot 的 (pos,w) 一次全取、8 个 uint4
// 载入互不依赖（现役 `for j` 串行链：3 块 × 8 次依赖载入）。
// `acc += w_j * y_j` 的 j 序不变 ⇒ **逐位一致**。
extern "C" __global__ void owl_bench_combine8_f16(
    const __half* __restrict__ ye, const float* __restrict__ disp,
    __half* __restrict__ y, const int t, const int k, const int h) {
    const int n = t * k;
    const int row = (int)blockIdx.x;
    if (row >= t || k != 8) return;
    const int tid = (int)threadIdx.x;
    const int stride = (int)blockDim.x * 8;
    int pos[8];
    float w[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        pos[j] = (int)disp[2 * n + row * 8 + j];
        w[j] = disp[n + pos[j]];
    }
    for (int c0 = (int)blockIdx.y * stride + tid * 8; c0 < (h & ~7); c0 += stride) {
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint4 v = *reinterpret_cast<const uint4*>(ye + (size_t)pos[j] * h + c0);
            const __half* hv = reinterpret_cast<const __half*>(&v);
            #pragma unroll
            for (int e = 0; e < 8; ++e) acc[e] += w[j] * __half2float(hv[e]);
        }
        uint4 ov;
        __half* ho = reinterpret_cast<__half*>(&ov);
        #pragma unroll
        for (int e = 0; e < 8; ++e) ho[e] = __float2half(acc[e]);
        *reinterpret_cast<uint4*>(y + (size_t)row * h + c0) = ov;
    }
}
"#;

/// 候选③：生产 router 的 body + §35 的两层 top-k（与 `moe_router.cu` 同模块编译，
/// 因为要复用 `owl_router_key` / `owl_router_block_max`）。
const SRC_R2L: &str = r#"
// 候选③：router（topk）—— 把 §35 的**两层选择**（每 warp 本地 top-k → warp0 归并）
// 搬进生产 router 的 body（不动 out 布局、不动 off 段）。现役 8 轮 block-max
// 每轮 3 个 `__syncthreads`（`owl_router_block_max` 里的收尾屏障）⇒ 24 个块屏障；
// 本核只有 2 个。选择键同 `owl_router_key` ⇒ weights/ids **逐位一致**。
extern "C" __global__ void owl_bench_router_2l_f32(
    const float* __restrict__ logits, float* __restrict__ out,
    const int t, const int e, const int lstride, const int k, const int norm_topk) {
    __shared__ float p[1024];
    __shared__ unsigned char chosen[1024];
    __shared__ float red[32];
    __shared__ unsigned int lo[32], hi[32];
    __shared__ float sel_val[32];
    __shared__ int sel_idx[32];
    __shared__ float sel_sum;
    __shared__ unsigned long long wtop[32][32];

    const int row = (int)blockIdx.x;
    if (row >= t) return;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nwarp = (int)(blockDim.x >> 5);
    const float* lg = logits + (size_t)row * (size_t)lstride;
    float* ow = out + (size_t)row * k;
    float* oi = out + (size_t)t * k + (size_t)row * k;

    for (int i = tid; i < e; i += (int)blockDim.x) chosen[i] = 0;

    float m = -INFINITY;
    for (int i = tid; i < e; i += (int)blockDim.x) m = fmaxf(m, lg[i]);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) m = fmaxf(m, __shfl_down_sync(0xffffffffu, m, off));
    if (lane == 0) red[warp] = m;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < nwarp) ? red[lane] : -INFINITY;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, off));
        if (lane == 0) red[0] = v;
    }
    __syncthreads();
    const float row_max = red[0];

    float tot = 0.0f;
    for (int i = tid; i < e; i += (int)blockDim.x) {
        const float v = expf(lg[i] - row_max);
        p[i] = v;
        tot += v;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) tot += __shfl_down_sync(0xffffffffu, tot, off);
    if (lane == 0) red[warp] = tot;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < nwarp) ? red[lane] : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if (lane == 0) red[0] = v;
    }
    __syncthreads();
    const float p_total = red[0];

    if (e <= (int)blockDim.x && k <= 32) {
        unsigned long long key = (tid < e) ? owl_router_key(p[tid], tid) : 0ull;
        for (int j = 0; j < k; ++j) {
            unsigned long long best = key;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const unsigned long long o = __shfl_down_sync(0xffffffffu, best, off);
                if (o > best) best = o;
            }
            best = __shfl_sync(0xffffffffu, best, 0);
            if (lane == 0) wtop[warp][j] = best;
            if (key == best) key = 0ull;
        }
        __syncthreads();
        if (warp == 0) {
            const int nc = nwarp * k;
            unsigned long long c0 = (lane < nc) ? wtop[lane / k][lane % k] : 0ull;
            unsigned long long c1 = (lane + 32 < nc) ? wtop[(lane + 32) / k][(lane + 32) % k] : 0ull;
            for (int j = 0; j < k; ++j) {
                unsigned long long best = (c0 > c1) ? c0 : c1;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    const unsigned long long o = __shfl_down_sync(0xffffffffu, best, off);
                    if (o > best) best = o;
                }
                best = __shfl_sync(0xffffffffu, best, 0);
                if (c0 == best) c0 = 0ull; else if (c1 == best) c1 = 0ull;
                float bv; int bi;
                owl_router_unkey(best, &bv, &bi);
                if (lane == 0) {
                    if (bi < 0 || bi >= e) { bv = 0.0f; bi = 0; }
                    sel_val[j] = bv;
                    sel_idx[j] = bi;
                }
            }
        }
    } else {
        for (int j = 0; j < k; ++j) {
            unsigned long long best = 0ull;
            for (int i = tid; i < e; i += (int)blockDim.x) {
                if (chosen[i]) continue;
                const unsigned long long kk = owl_router_key(p[i], i);
                if (kk > best) best = kk;
            }
            best = owl_router_block_max(best, tid, (int)blockDim.x, lo, hi);
            float bv; int bi;
            owl_router_unkey(best, &bv, &bi);
            if (tid == 0) {
                if (bi < 0 || bi >= e) { bv = 0.0f; bi = 0; } else { chosen[bi] = 1; }
                sel_val[j] = bv;
                sel_idx[j] = bi;
            }
            __syncthreads();
        }
    }
    if (tid == 0) {
        float s = 0.0f;
        if (norm_topk) { for (int q = 0; q < k; ++q) s += sel_val[q]; } else { s = p_total; }
        sel_sum = s;
        if (!(sel_sum > 0.0f)) sel_sum = 1.0f;
    }
    __syncthreads();
    for (int j = tid; j < k; j += (int)blockDim.x) {
        ow[j] = sel_val[j] / sel_sum;
        oi[j] = (float)sel_idx[j];
    }
}

"#;

// ---- 裸图（与生产同款：flags = 0、THREAD_LOCAL、单流）----------------------
struct RawGraph {
    exec: cudarc::driver::sys::CUgraphExec,
    graph: cudarc::driver::sys::CUgraph,
}

impl RawGraph {
    fn begin(ctx: &CudaContext, stream: &CudaStream) -> Self {
        ctx.bind_to_thread().unwrap();
        unsafe {
            cudarc::driver::result::stream::begin_capture(
                stream.cu_stream(),
                cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
            )
        }
        .expect("begin_capture");
        Self {
            exec: std::ptr::null_mut(),
            graph: std::ptr::null_mut(),
        }
    }

    fn end(ctx: &CudaContext, stream: &CudaStream) -> Self {
        ctx.bind_to_thread().unwrap();
        let graph = unsafe { cudarc::driver::result::stream::end_capture(stream.cu_stream()) }
            .expect("end_capture");
        assert!(!graph.is_null(), "空图");
        let mut exec: cudarc::driver::sys::CUgraphExec = std::ptr::null_mut();
        let rc = unsafe { cudarc::driver::sys::cuGraphInstantiateWithFlags(&mut exec, graph, 0) };
        assert_eq!(
            rc,
            cudarc::driver::sys::CUresult::CUDA_SUCCESS,
            "instantiate: {rc:?}"
        );
        Self { exec, graph }
    }

    fn launch(&self, ctx: &CudaContext, stream: &CudaStream) {
        ctx.bind_to_thread().unwrap();
        let rc = unsafe { cudarc::driver::sys::cuGraphLaunch(self.exec, stream.cu_stream()) };
        assert_eq!(
            rc,
            cudarc::driver::sys::CUresult::CUDA_SUCCESS,
            "graph_launch: {rc:?}"
        );
    }
}

impl Drop for RawGraph {
    fn drop(&mut self) {
        unsafe {
            if !self.exec.is_null() {
                let _ = cudarc::driver::sys::cuGraphExecDestroy(self.exec);
            }
            if !self.graph.is_null() {
                let _ = cudarc::driver::sys::cuGraphDestroy(self.graph);
            }
        }
    }
}

fn compile(ctx: &Arc<CudaContext>, src: &str, entry: &str) -> CudaFunction {
    let ptx = cudarc::nvrtc::compile_ptx_with_opts(
        src,
        cudarc::nvrtc::CompileOptions {
            arch: Some("compute_86"),
            include_paths: vec!["/usr/local/cuda/include".into()],
            ..Default::default()
        },
    )
    .expect("nvrtc");
    ctx.load_module(ptx)
        .expect("mod")
        .load_function(entry)
        .expect("fn")
}

fn f16s(len: usize, seed: u64) -> Vec<u16> {
    let mut x = seed | 1;
    (0..len)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            half::f16::from_f32(((x % 2001) as f32 - 1000.0) / 1000.0).to_bits()
        })
        .collect()
}
fn f32s(len: usize, seed: u64) -> Vec<f32> {
    let mut x = seed | 1;
    (0..len)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            ((x % 2001) as f32 - 1000.0) / 1000.0
        })
        .collect()
}

const T: usize = 3;
const E: usize = 256;
const K: usize = 8;
const HID: usize = 2048;
const N: usize = T * K;
const LAYERS: usize = 8; // 图内每层一块不同权重（防 L2 偏置）

// 生产 grid/block（逐项照 driver.rs）
// 2026-12-23: 生产 `owl_moe_router_sg_f16` 改一 CTA 一列、block=m*32（token warp 同 CTA 共享 L1）。
const SG_GRID: (u32, u32) = ((E + 1) as u32, 1); // (257, 1)
const SG_BLOCK: u32 = (T * 32) as u32; // 96
// 候选 tm 仍是旧几何（一 CTA 8 列、token 进内层）
const SG_TM_GRID: (u32, u32) = (E.div_ceil(8) as u32 + 1, 1);
const SG_TM_BLOCK: u32 = 256;
const TK_GRID: u32 = T as u32;
const TK_BLOCK: u32 = 256;
const OF_BLOCK: u32 = 1024; // ← driver: moe_offsets_f32 block = 1024（旧台子写 256，口径偏了）
const DP_GRID: u32 = E as u32;
const DP_BLOCK: u32 = 256;
const RK_BLOCK: u32 = 256;
const CF_GRID: (u32, u32) = (T as u32, HID.div_ceil(256 * 8) as u32); // (3, 1)
const CF_BLOCK: u32 = 256;

fn cfg(grid: (u32, u32, u32), block: u32) -> LaunchConfig {
    LaunchConfig {
        grid_dim: grid,
        block_dim: (block, 1, 1),
        shared_mem_bytes: 0,
    }
}

struct Bufs {
    x16: CudaSlice<u16>,
    wr: CudaSlice<f32>,
    wsg: CudaSlice<f32>,
    logits: CudaSlice<f32>,
    logits2: CudaSlice<f32>,
    scratch: CudaSlice<f32>,
    tk: CudaSlice<f32>,
    tk2: CudaSlice<f32>,
    rp_w: CudaSlice<f32>,
    rp_i: CudaSlice<f32>,
    route: CudaSlice<f32>,
    off: CudaSlice<f32>,
    disp: CudaSlice<f32>,
    inv: CudaSlice<u32>,
    ye: CudaSlice<u16>,
    y: CudaSlice<u16>,
    y2: CudaSlice<u16>,
    noop_p: CudaSlice<f32>,
}

struct Env {
    st: Arc<CudaStream>,
    f_sg: CudaFunction,
    f_tm: CudaFunction,
    f_tk: CudaFunction,
    f_2l: CudaFunction,
    f_of: CudaFunction,
    f_dp: CudaFunction,
    f_rk: CudaFunction,
    f_cf: CudaFunction,
    f_c8: CudaFunction,
    f_rp: CudaFunction,
    f_noop: CudaFunction,
}

impl Env {
    fn sg(&self, b: &mut Bufs, l: usize) {
        let (a0, a1) = (l * E * HID, (l + 1) * E * HID);
        let (s0, s1) = (l * HID, (l + 1) * HID);
        unsafe {
            self.st
                .launch_builder(&self.f_sg)
                .arg(&b.x16)
                .arg(&b.wr.slice(a0..a1))
                .arg(&b.wsg.slice(s0..s1))
                .arg(&mut b.logits)
                .arg(&(T as i32))
                .arg(&(HID as i32))
                .arg(&(E as i32))
                .launch(cfg((SG_GRID.0, SG_GRID.1, 1), SG_BLOCK))
                .unwrap();
        }
    }

    fn sg_tm(&self, b: &mut Bufs, l: usize) {
        let (a0, a1) = (l * E * HID, (l + 1) * E * HID);
        let (s0, s1) = (l * HID, (l + 1) * HID);
        unsafe {
            self.st
                .launch_builder(&self.f_tm)
                .arg(&b.x16)
                .arg(&b.wr.slice(a0..a1))
                .arg(&b.wsg.slice(s0..s1))
                .arg(&mut b.logits2)
                .arg(&(T as i32))
                .arg(&(HID as i32))
                .arg(&(E as i32))
                .launch(cfg((SG_TM_GRID.0, 1, 1), SG_TM_BLOCK))
                .unwrap();
        }
    }

    fn tk(&self, b: &mut Bufs, logits: usize) {
        let lg = if logits == 0 { &b.logits } else { &b.logits2 };
        unsafe {
            self.st
                .launch_builder(&self.f_tk)
                .arg(lg)
                .arg(&mut b.scratch)
                .arg(&mut b.tk)
                .arg(&(T as i32))
                .arg(&(E as i32))
                .arg(&((E + 1) as i32))
                .arg(&(K as i32))
                .arg(&1i32)
                .arg(&0i32)
                .launch(cfg((TK_GRID, 1, 1), TK_BLOCK))
                .unwrap();
        }
    }
    fn tk_nooff(&self, b: &mut Bufs, logits: usize) {
        let lg = if logits == 0 { &b.logits } else { &b.logits2 };
        unsafe {
            self.st
                .launch_builder(&self.f_tk)
                .arg(lg)
                .arg(&mut b.scratch)
                .arg(&mut b.tk)
                .arg(&(T as i32))
                .arg(&(E as i32))
                .arg(&((E + 1) as i32))
                .arg(&(K as i32))
                .arg(&1i32)
                .arg(&2i32)
                .launch(cfg((TK_GRID, 1, 1), TK_BLOCK))
                .unwrap();
        }
    }

    fn tk_2l(&self, b: &mut Bufs, _l: usize) {
        unsafe {
            self.st
                .launch_builder(&self.f_2l)
                .arg(&b.logits)
                .arg(&mut b.tk2)
                .arg(&(T as i32))
                .arg(&(E as i32))
                .arg(&((E + 1) as i32))
                .arg(&(K as i32))
                .arg(&1i32)
                .launch(cfg((TK_GRID, 1, 1), TK_BLOCK))
                .unwrap();
        }
    }

    /// 2026-12-23: 生产核几何固定为（一列一 CTA、block=m*32），旧 warps/块扫描失效，
    /// 这里直接跑生产几何（保留调用点/汇总格式）。
    fn sgw(&self, b: &mut Bufs, l: usize, _warps: u32) {
        self.sg(b, l);
    }

    fn of(&self, b: &mut Bufs, _l: usize) {
        let ids = b.tk.slice(N..2 * N);
        unsafe {
            self.st
                .launch_builder(&self.f_of)
                .arg(&ids)
                .arg(&mut b.off)
                .arg(&(N as i32))
                .arg(&(E as i32))
                .arg(&MINUS1) // skip：无哨兵
                .launch(cfg((1, 1, 1), OF_BLOCK))
                .unwrap();
        }
    }

    fn dp(&self, b: &mut Bufs, _l: usize) {
        let ids = b.tk.slice(N..2 * N);
        let w = b.tk.slice(0..N);
        unsafe {
            self.st
                .launch_builder(&self.f_dp)
                .arg(&ids)
                .arg(&w)
                .arg(&b.off)
                .arg(&mut b.disp)
                .arg(&mut b.inv)
                .arg(&(N as i32))
                .arg(&(E as i32))
                .arg(&(K as i32))
                .launch(cfg((DP_GRID, 1, 1), DP_BLOCK))
                .unwrap();
        }
    }

    fn rk(&self, b: &mut Bufs, _l: usize) {
        let ids = b.tk.slice(N..2 * N);
        let w = b.tk.slice(0..N);
        unsafe {
            self.st
                .launch_builder(&self.f_rk)
                .arg(&ids)
                .arg(&w)
                .arg(&mut b.disp)
                .arg(&mut b.inv)
                .arg(&mut b.route)
                .arg(&mut b.off)
                .arg(&(N as i32))
                .arg(&(E as i32))
                .arg(&(K as i32))
                .launch(cfg((1, 1, 1), RK_BLOCK))
                .unwrap();
        }
    }

    fn cf(&self, b: &mut Bufs, l: usize) {
        let (y0, y1) = (l * N * HID, (l + 1) * N * HID);
        let (o0, o1) = (l * T * HID, (l + 1) * T * HID);
        unsafe {
            self.st
                .launch_builder(&self.f_cf)
                .arg(&b.ye.slice(y0..y1))
                .arg(&b.disp)
                .arg(&mut b.y.slice_mut(o0..o1))
                .arg(&(T as i32))
                .arg(&(K as i32))
                .arg(&(HID as i32))
                .launch(cfg((CF_GRID.0, CF_GRID.1, 1), CF_BLOCK))
                .unwrap();
        }
    }

    fn c8(&self, b: &mut Bufs, l: usize) {
        let (y0, y1) = (l * N * HID, (l + 1) * N * HID);
        unsafe {
            self.st
                .launch_builder(&self.f_c8)
                .arg(&b.ye.slice(y0..y1))
                .arg(&b.disp)
                .arg(&mut b.y2)
                .arg(&(T as i32))
                .arg(&(K as i32))
                .arg(&(HID as i32))
                .launch(cfg((CF_GRID.0, 1, 1), CF_BLOCK))
                .unwrap();
        }
    }

    fn rp(&self, b: &mut Bufs, _l: usize) {
        unsafe {
            self.st
                .launch_builder(&self.f_rp)
                .arg(&b.logits)
                .arg(&mut b.rp_w)
                .arg(&mut b.rp_i)
                .arg(&mut b.disp)
                .arg(&mut b.inv)
                .arg(&b.scratch)
                .arg(&mut b.off)
                .arg(&(T as i32))
                .arg(&(E as i32))
                .arg(&((E + 1) as i32))
                .arg(&(K as i32))
                .arg(&1i32)
                .launch(cfg((TK_GRID, 1, 1), TK_BLOCK))
                .unwrap();
        }
    }

    fn noop(&self, b: &mut Bufs, n: usize) {
        unsafe {
            for _ in 0..n {
                self.st
                    .launch_builder(&self.f_noop)
                    .arg(&mut b.noop_p)
                    .launch(cfg((1, 1, 1), 256))
                    .unwrap();
            }
        }
    }
}

type Emit = fn(&Env, &mut Bufs, usize);

/// 图内测「一层」：`LAYERS` 层不同权重切片，返回 µs/层。
fn graph_layer(
    env: &Env,
    ctx: &Arc<CudaContext>,
    b: &mut Bufs,
    bench: &mut dyn FnMut(&str, &mut dyn FnMut()) -> f64,
    name: &str,
    emit: Emit,
) -> f64 {
    let _g = RawGraph::begin(ctx, &env.st);
    for l in 0..LAYERS {
        emit(env, b, l);
    }
    let g = RawGraph::end(ctx, &env.st);
    let ctx2 = ctx.clone();
    let st2 = env.st.clone();
    let mut f = move || g.launch(&ctx2, &st2);
    bench(name, &mut f) / LAYERS as f64
}

fn main_test() {
    let Some(ord) = owl_shared::env_reader::parse::<usize>("OWL_TEST_DEVICE") else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let ctx = CudaContext::new(ord).expect("ctx");
    ctx.bind_to_thread().expect("bind");
    // 图捕获铁律：cudarc 默认给每次 launch 挂跨流事件等待 ⇒ 捕获窗内 = 依赖
    // 未捕获工作 → CAPTURE_ISOLATION。全进程只用一条流、事件秩序自己管。
    unsafe { ctx.disable_event_tracking() };
    let st = ctx.new_stream().expect("stream");
    eprintln!("[moe-ctl] device = {}", ctx.name().unwrap_or_default());

    let fix = |src: &str| -> String {
        src.replace(
            "#include <cstdint>",
            "typedef unsigned int uint32_t; typedef int int32_t;\n#define INFINITY (__int_as_float(0x7f800000))",
        )
    };
    let env = Env {
        st: st.clone(),
        f_sg: compile(&ctx, &fix(SRC_SG), "owl_moe_router_sg_f16"),
        f_tm: compile(&ctx, SRC_EXTRA, "owl_bench_router_sg_tm_f16"),
        f_tk: compile(
            &ctx,
            &format!("{}\n{}", fix(SRC_TK), SRC_R2L),
            "owl_moe_router_f32",
        ),
        f_2l: compile(
            &ctx,
            &format!("{}\n{}", fix(SRC_TK), SRC_R2L),
            "owl_bench_router_2l_f32",
        ),
        f_of: compile(&ctx, &fix(SRC_DP), "owl_moe_offsets_f32"),
        f_dp: compile(&ctx, &fix(SRC_DP), "owl_moe_dispatch_f32"),
        f_rk: compile(&ctx, &fix(SRC_DP), "owl_moe_rank_plan_f32"),
        f_cf: compile(&ctx, &fix(SRC_DP), "owl_moe_combine_f16"),
        f_c8: compile(&ctx, SRC_EXTRA, "owl_bench_combine8_f16"),
        f_rp: compile(
            &ctx,
            &SRC_RP.replace("INFINITY", "(__int_as_float(0x7f800000))"),
            "owl_moe_route_plan_f32",
        ),
        f_noop: compile(&ctx, SRC_EXTRA, "owl_bench_noop"),
    };

    let x = f16s(T * HID, 0x11);
    let wr = f32s(LAYERS * E * HID, 0x22);
    let wsg = f32s(LAYERS * HID, 0x33);
    let ye_h = f16s(LAYERS * N * HID, 0x44);
    let mut b = Bufs {
        x16: st.clone_htod(&x).unwrap(),
        wr: st.clone_htod(&wr).unwrap(),
        wsg: st.clone_htod(&wsg).unwrap(),
        logits: st.alloc_zeros::<f32>(T * (E + 1)).unwrap(),
        logits2: st.alloc_zeros::<f32>(T * (E + 1)).unwrap(),
        scratch: st.alloc_zeros::<f32>(E + 1).unwrap(),
        tk: st.alloc_zeros::<f32>(2 * N + E + 1).unwrap(),
        tk2: st.alloc_zeros::<f32>(2 * N).unwrap(),
        rp_w: st.alloc_zeros::<f32>(N).unwrap(),
        rp_i: st.alloc_zeros::<f32>(N).unwrap(),
        route: st.alloc_zeros::<f32>(N).unwrap(),
        off: st.alloc_zeros::<f32>(E + 1).unwrap(),
        disp: st.alloc_zeros::<f32>(3 * N).unwrap(),
        inv: st.alloc_zeros::<u32>(N).unwrap(),
        ye: st.clone_htod(&ye_h).unwrap(),
        y: st.alloc_zeros::<u16>(LAYERS * T * HID).unwrap(),
        y2: st.alloc_zeros::<u16>(T * HID).unwrap(),
        noop_p: st.alloc_zeros::<f32>(8).unwrap(),
    };

    // ── 计时器：L2 冲刷 + p50（与生产 perf-dump 同口径：p50 不看单轮）────
    let flush = vec![0u8; 64 << 20];
    let mut d_flush = st.clone_htod(&flush).unwrap();
    let mut bench = |name: &str, f: &mut dyn FnMut()| -> f64 {
        let t0 = Instant::now();
        while t0.elapsed().as_millis() < 200 {
            for _ in 0..20 {
                f();
            }
            st.synchronize().unwrap();
        }
        let mut ts = Vec::new();
        for _ in 0..11 {
            st.memcpy_htod(&flush, &mut d_flush).unwrap();
            st.synchronize().unwrap();
            let t = Instant::now();
            f();
            st.synchronize().unwrap();
            ts.push(t.elapsed().as_secs_f64() * 1e6);
        }
        ts.sort_by(|a, c| a.partial_cmp(c).unwrap());
        let p50 = ts[ts.len() / 2];
        eprintln!("[moe-ctl] {name:<30} {p50:8.3} µs");
        p50
    };

    // ── 0. 正确性：候选核必须逐字节 ───────────────────────────────────────
    env.sg(&mut b, 0);
    env.sg_tm(&mut b, 0);
    env.tk(&mut b, 0);
    env.rk(&mut b, 0);
    env.cf(&mut b, 0);
    env.c8(&mut b, 0);
    st.synchronize().unwrap();
    assert_eq!(
        st.clone_dtoh(&b.logits).unwrap(),
        st.clone_dtoh(&b.logits2).unwrap(),
        "候选①（权重读一次）logits 不逐字节"
    );
    {
        let yv = b.y.slice(0..T * HID);
        assert_eq!(
            st.clone_dtoh(&yv).unwrap(),
            st.clone_dtoh(&b.y2).unwrap(),
            "候选②（combine 8-way ILP）输出不逐字节"
        );
    }
    env.tk_2l(&mut b, 0);
    st.synchronize().unwrap();
    {
        let a: Vec<f32> = st.clone_dtoh(&b.tk).unwrap();
        let c: Vec<f32> = st.clone_dtoh(&b.tk2).unwrap();
        assert_eq!(&a[..N], &c[..N], "候选③ weights 不逐字节");
        assert_eq!(&a[N..2 * N], &c[N..2 * N], "候选③ ids 不逐字节");
    }
    let off = st.clone_dtoh(&b.off).unwrap();
    assert_eq!(off[E] as usize, N, "rank_plan 覆盖不对");
    eprintln!("[moe-ctl] 候选核逐字节门 ✓（logits / combine）；rank_plan 覆盖 ✓");

    // ── 1. host-loop 单发（含宿主发射 ~2-3 µs，仅作对照）──────────────────
    eprintln!("[moe-ctl] ── host-loop（含宿主发射；对照用）──");
    let h_noop1;
    let h_noop4;
    {
        let mut f = || env.sg(&mut b, 0);
        bench("router_sg_f16 (33×3)", &mut f);
        let mut f = || env.tk(&mut b, 0);
        bench("router_f32 (3×1)", &mut f);
        let mut f = || env.tk_nooff(&mut b, 0);
        bench("router_f32 nooff (3×1)", &mut f);
        let mut f = || env.of(&mut b, 0);
        bench("offsets_f32 (1×1024)", &mut f);
        let mut f = || env.dp(&mut b, 0);
        bench("dispatch_f32 (256×256)", &mut f);
        let mut f = || env.rk(&mut b, 0);
        bench("rank_plan_f32 (1×256)", &mut f);
        let mut f = || env.cf(&mut b, 0);
        bench("combine_f16 (3×1)", &mut f);
        let mut f = || env.noop(&mut b, 1);
        h_noop1 = bench("noop ×1", &mut f);
        let mut f = || env.noop(&mut b, 4);
        h_noop4 = bench("noop ×4", &mut f);
    }
    let host_floor = (h_noop4 - h_noop1) / 3.0;
    eprintln!("[moe-ctl] ⇒ host 每发地板 ≈ {host_floor:.3} µs");

    // ── 2. in-graph ──────────────────────────────────────────────────────
    eprintln!("[moe-ctl] ── in-graph（生产同款：单流捕获 + flags=0）──");
    let mut noop_pts: Vec<(usize, f64)> = Vec::new();
    for &rep in &[1usize, 2, 4, 8] {
        let _g = RawGraph::begin(&ctx, &st);
        env.noop(&mut b, rep);
        let g = RawGraph::end(&ctx, &st);
        let ctx2 = ctx.clone();
        let st2 = st.clone();
        let mut f = move || g.launch(&ctx2, &st2);
        let us = bench(&format!("graph: noop ×{rep}"), &mut f);
        noop_pts.push((rep, us));
    }
    let floor_us = (noop_pts[3].1 - noop_pts[0].1) / (noop_pts[3].0 - noop_pts[0].0) as f64;
    eprintln!("[moe-ctl] ⇒ **图内每节点地板 ≈ {floor_us:.3} µs**");

    let sg_us = graph_layer(
        &env,
        &ctx,
        &mut b,
        &mut bench,
        "graph: router_sg_f16 ×8",
        |e, b, l| e.sg(b, l),
    );
    let mut sgd = Vec::new();
    for w in [1u32, 2, 4, 8, 16] {
        let us = graph_layer(
            &env,
            &ctx,
            &mut b,
            &mut bench,
            &format!("graph: router_sg_f16 warps={w} ×8"),
            {
                // 需要把 w 带进 fn 指针：用一个微小的静态分发
                match w {
                    1 => (|e: &Env, b: &mut Bufs, l: usize| e.sgw(b, l, 1)) as Emit,
                    2 => |e, b, l| e.sgw(b, l, 2),
                    4 => |e, b, l| e.sgw(b, l, 4),
                    8 => |e, b, l| e.sgw(b, l, 8),
                    _ => |e, b, l| e.sgw(b, l, 16),
                }
            },
        );
        sgd.push((w, us));
    }
    let tm_us = graph_layer(
        &env,
        &ctx,
        &mut b,
        &mut bench,
        "graph: router_sg_tm ×8",
        |e, b, l| e.sg_tm(b, l),
    );
    let tk_us = graph_layer(
        &env,
        &ctx,
        &mut b,
        &mut bench,
        "graph: router_f32 ×8",
        |e, b, _l| e.tk(b, 0),
    );
    let tk_nooff_us = graph_layer(
        &env,
        &ctx,
        &mut b,
        &mut bench,
        "graph: router_f32 nooff ×8",
        |e, b, _l| e.tk_nooff(b, 0),
    );
    let of_us = graph_layer(
        &env,
        &ctx,
        &mut b,
        &mut bench,
        "graph: offsets_f32 ×8",
        |e, b, l| e.of(b, l),
    );
    let dp_us = graph_layer(
        &env,
        &ctx,
        &mut b,
        &mut bench,
        "graph: dispatch_f32 ×8",
        |e, b, l| e.dp(b, l),
    );
    let rk_us = graph_layer(
        &env,
        &ctx,
        &mut b,
        &mut bench,
        "graph: rank_plan_f32 ×8",
        |e, b, l| e.rk(b, l),
    );
    let cf_us = graph_layer(
        &env,
        &ctx,
        &mut b,
        &mut bench,
        "graph: combine_f16 ×8",
        |e, b, l| e.cf(b, l),
    );
    let c8_us = graph_layer(
        &env,
        &ctx,
        &mut b,
        &mut bench,
        "graph: combine8_f16 ×8",
        |e, b, l| e.c8(b, l),
    );
    let rp_us = graph_layer(
        &env,
        &ctx,
        &mut b,
        &mut bench,
        "graph: route_plan(§32) ×8",
        |e, b, l| e.rp(b, l),
    );
    let r2_us = graph_layer(
        &env,
        &ctx,
        &mut b,
        &mut bench,
        "graph: router_2l ×8",
        |e, b, l| e.tk_2l(b, l),
    );

    // 候选链 A：生产 4 发但 router 换两层选择
    let chain_2l = graph_layer(
        &env,
        &ctx,
        &mut b,
        &mut bench,
        "graph: 4 发链+2l router ×8",
        |e, b, l| {
            e.sg(b, l);
            e.tk_2l(b, l);
            e.rk(b, l);
            e.cf(b, l);
        },
    );
    // 候选链 B：2l router + combine8
    let chain_2lb = graph_layer(
        &env,
        &ctx,
        &mut b,
        &mut bench,
        "graph: 2l router+combine8 ×8",
        |e, b, l| {
            e.sg(b, l);
            e.tk_2l(b, l);
            e.rk(b, l);
            e.c8(b, l);
        },
    );

    // 2.2 整链
    let chain_new = graph_layer(
        &env,
        &ctx,
        &mut b,
        &mut bench,
        "graph: 生产 4 发链 ×8",
        |e, b, l| {
            e.sg(b, l);
            e.tk(b, 0);
            e.rk(b, l);
            e.cf(b, l);
        },
    );
    let chain_old = graph_layer(
        &env,
        &ctx,
        &mut b,
        &mut bench,
        "graph: 旧 5 发链 ×8",
        |e, b, l| {
            e.sg(b, l);
            e.tk(b, 0);
            e.of(b, l);
            e.dp(b, l);
            e.cf(b, l);
        },
    );
    let chain_cand = graph_layer(
        &env,
        &ctx,
        &mut b,
        &mut bench,
        "graph: 候选 4 发链 ×8",
        |e, b, l| {
            e.sg_tm(b, l);
            e.tk(b, 1);
            e.rk(b, l);
            e.c8(b, l);
        },
    );

    // ── 3. 账 ───────────────────────────────────────────────────────────
    eprintln!("[moe-ctl] ── 汇总（µs/层 @ T=3, E=256, K=8；×40 层 = ms/轮）──");
    let row = |name: &str, us: f64| {
        eprintln!(
            "[moe-ctl] {name:<22} {us:7.3} µs/层  地板占比 {:5.1}%  ×40 = {:6.3} ms/轮",
            floor_us / us * 100.0,
            us * 40.0 / 1000.0
        );
    };
    row("router_sg_f16", sg_us);
    row("router_f32(topk)", tk_us);
    row("router_f32 nooff", tk_nooff_us);
    row("offsets_f32", of_us);
    row("dispatch_f32", dp_us);
    row("rank_plan_f32", rk_us);
    row("combine_f16", cf_us);
    row("route_plan(§32)", rp_us);
    row("[候选] router_sg_tm", tm_us);
    row("[候选] router_2l", r2_us);
    row("[候选] combine8", c8_us);
    for (w, us) in &sgd {
        eprintln!(
            "[moe-ctl] router_sg warps={w:<2}      {us:7.3} µs/层  ×40 = {:6.3} ms/轮",
            us * 40.0 / 1000.0
        );
    }
    eprintln!(
        "[moe-ctl] 4 发链+2l router = {chain_2l:.3} µs/层 → {:.3} ms/轮（{:+.3} vs 生产）",
        chain_2l * 40.0 / 1000.0,
        (chain_2l - chain_new) * 40.0 / 1000.0
    );
    eprintln!(
        "[moe-ctl] 2l router+combine8 = {chain_2lb:.3} µs/层 → {:.3} ms/轮（{:+.3} vs 生产）",
        chain_2lb * 40.0 / 1000.0,
        (chain_2lb - chain_new) * 40.0 / 1000.0
    );
    eprintln!(
        "[moe-ctl] 生产 4 发链 = {chain_new:.3} µs/层 → {:.3} ms/轮",
        chain_new * 40.0 / 1000.0
    );
    eprintln!(
        "[moe-ctl] 旧   5 发链 = {chain_old:.3} µs/层 → {:.3} ms/轮",
        chain_old * 40.0 / 1000.0
    );
    eprintln!(
        "[moe-ctl] 候选 4 发链 = {chain_cand:.3} µs/层 → {:.3} ms/轮（{:+.3} ms/轮 vs 生产）",
        chain_cand * 40.0 / 1000.0,
        (chain_cand - chain_new) * 40.0 / 1000.0
    );
    eprintln!(
        "[moe-ctl] 地板账：4 节点 × {floor_us:.3} = {:.3} µs = 链的 {:5.1}%",
        4.0 * floor_us,
        4.0 * floor_us / chain_new * 100.0
    );
}

#[test]
fn moe_control_production() {
    main_test();
}

/// **候选③（两层 top-k）vs 生产 router 的逐字节门**。
/// 生产只留 8 轮 block-max 一条路；候选源码住在本台子的 `SRC_R2L`
/// （与 `moe_router.cu` 同模块编译，复用 `owl_router_key` 等 helper）。
/// 用恶心输入扫：随机、大量并列、全等、极负、单点极大；扫 (T,E) 组合。
#[test]
fn router_two_level_parity() {
    let Some(ord) = owl_shared::env_reader::parse::<usize>("OWL_TEST_DEVICE") else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let ctx = CudaContext::new(ord).expect("ctx");
    ctx.bind_to_thread().expect("bind");
    let st = ctx.new_stream().expect("stream");
    let fix = |src: &str| -> String {
        src.replace(
            "#include <cstdint>",
            "typedef unsigned int uint32_t; typedef int int32_t;\n#define INFINITY (__int_as_float(0x7f800000))",
        )
    };
    let prod_src = fix(SRC_TK);
    let cand_src = format!("{}\n{}", prod_src, SRC_R2L);
    let f_prod = compile(&ctx, &prod_src, "owl_moe_router_f32");
    let f_cand = compile(&ctx, &cand_src, "owl_bench_router_2l_f32");

    let mut d_lg = st.alloc_zeros::<f32>(3 * (E + 1)).unwrap();
    let mut o_a = st.alloc_zeros::<f32>(2 * N + E + 1).unwrap();
    let mut o_b = st.alloc_zeros::<f32>(2 * N + E + 1).unwrap();
    let cfg_tk = cfg((3u32, 1, 1), TK_BLOCK);

    for &(tt, ee) in &[(1usize, 256usize), (2, 256), (3, 256), (1, 128), (3, 128)] {
        let mut variants: Vec<(&str, Vec<f32>)> = Vec::new();
        variants.push(("随机", f32s(tt * (E + 1), 0x99 + tt as u64)));
        let q: Vec<f32> = (0..tt * (E + 1))
            .map(|i| [0.5f32, -1.0, 2.0, 0.0][i % 4])
            .collect();
        variants.push(("4 值并列", q));
        variants.push(("全等", vec![0.25f32; tt * (E + 1)]));
        variants.push(("全负", vec![-50.0f32; tt * (E + 1)]));
        let mut spike = vec![-100.0f32; tt * (E + 1)];
        for t in 0..tt {
            spike[t * (E + 1) + 7 * (t + 1)] = 100.0;
        }
        variants.push(("单点极大", spike));

        for (name, v) in &variants {
            // 每个变体前清输出：不同 (T,E) 的布局不同（ids 段起点 = t·k），
            // 不清会把上一轮的残值当成本轮结果（自伤的假门）。
            st.memcpy_htod(&vec![0f32; 2 * N + E + 1], &mut o_a)
                .unwrap();
            st.memcpy_htod(&vec![0f32; 2 * N + E + 1], &mut o_b)
                .unwrap();
            st.memcpy_htod(v, &mut d_lg).unwrap();
            unsafe {
                st.launch_builder(&f_prod)
                    .arg(&d_lg)
                    .arg(&mut d_lg.clone())
                    .arg(&mut o_a)
                    .arg(&(tt as i32))
                    .arg(&(ee as i32))
                    .arg(&((E + 1) as i32))
                    .arg(&(K as i32))
                    .arg(&1i32)
                    .arg(&0i32)
                    .launch(cfg_tk)
                    .unwrap();
                st.launch_builder(&f_cand)
                    .arg(&d_lg)
                    .arg(&mut o_b)
                    .arg(&(tt as i32))
                    .arg(&(ee as i32))
                    .arg(&((E + 1) as i32))
                    .arg(&(K as i32))
                    .arg(&1i32)
                    .launch(cfg_tk)
                    .unwrap();
            }
            st.synchronize().unwrap();
            let a: Vec<f32> = st.clone_dtoh(&o_a).unwrap();
            let b: Vec<f32> = st.clone_dtoh(&o_b).unwrap();
            for i in 0..2 * tt * K {
                assert_eq!(
                    a[i].to_bits(),
                    b[i].to_bits(),
                    "T={tt} E={ee} 变体「{name}」第 {i} 项不等：prod={} ({:#x}) vs 候选={} ({:#x})",
                    a[i],
                    a[i].to_bits(),
                    b[i],
                    b[i].to_bits()
                );
            }
            eprintln!(
                "[moe-ctl] parity T={tt} E={ee} 「{name}」 ✓（weights+ids {} 项）",
                2 * tt * K
            );
        }
    }
}
