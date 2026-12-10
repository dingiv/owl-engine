// owl 通信算子族 —— **PP 段间 hand-off 的 ready/release 游标**（2026-12-16 M4-D2D）
//
// # 为什么需要这两个核
//
// Layer Split 的段间 hand-off 原来是 **host bounce**（`StageLink` = dtoh + htod）。
// 它的真成本不是 8 MiB，而是 **dtoh 必须排空 COMPUTE** ⇒ 首段设备时间（≈70 ms）
// 变成 host 的等待点。改成 P2P 之后（实测：跨卡读 6.7 GB/s，跨卡**写**被驱动拒
// `CUDA_ERROR_INVALID_VALUE` ⇒ 只能"消费端拉"），host 不再碰载荷，
// **跨卡次序就必须由设备自己保证**：
//
//   A: stage0(c) → 抄进 peer 槽 → publish(ready[slot] = seq)
//   B: wait(ready[slot] == seq) → 拉回本地 → …（stage1）… → publish(released[slot] = seq)
//   A: wait(released[slot] >= seq-1) → 才敢覆盖该槽
//
// 与 `ar_barrier.cu` 同一套原语（`ld.acquire.sys` / `st.release.sys` / globaltimer），
// 但**不用 credit 游标**：这里 seq 由 host 每 chunk 递增传入，槽数由调用方保证。
//
// # 纪律
//
// - 单 block（grid = 1）、`idx` 选中 32 位槽；`seq` 从 1 起递增（0 = "从未写过"）。
// - **超时**：`wait` 超时只置 `err[0] = 1` 并返回（不挂死、不静默读半状态）——
//   调用方下一次 D2H 必须检查它（响亮失败在上层）。
// - 数据可见性：发布方写数据 → `__syncthreads()` → 线程 0 release 发布；
//   等待方 acquire 读到 → `__syncthreads()` → 再读数据。
// - **不许**在图捕获期发射（自旋核与图回放互斥）。

#include <cuda_fp16.h>

/// 单调纳秒（与 `ar_barrier.cu` 同源手法）
__device__ __forceinline__ unsigned long long owl_ho_timer_ns() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

__device__ __forceinline__ void owl_ho_st_release_u32(unsigned int* p, unsigned int v) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ unsigned int owl_ho_ld_acquire_u32(const unsigned int* p) {
    unsigned int v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

// ── 发布：`flags[idx] = seq`（数据已写完之后发）───────────────────────────
extern "C" __global__ void owl_ho_publish(unsigned int* flags, int idx, int seq) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        owl_ho_st_release_u32(flags + idx, (unsigned int)seq);
    }
}

// ── 等待：自旋到 `flags[idx] >= seq`（无符号环绕比较：只认"到没到"）──────
extern "C" __global__ void owl_ho_wait(
    const unsigned int* flags,
    int idx,
    int seq,
    unsigned int* err,
    unsigned long long timeout_ns) {
    if (blockIdx.x != 0 || threadIdx.x != 0) {
        return;
    }
    const unsigned long long t0 = owl_ho_timer_ns();
    unsigned int spins = 0u;
    // 无符号差值 < 0x8000_0000 ⇒ got < seq（允许跳到 seq 之后：绝不卡死）
    while ((unsigned int)(owl_ho_ld_acquire_u32(flags + idx) - (unsigned int)seq) >=
           0x80000000u) {
        if (++spins > 4096u) {
            __nanosleep(200u);
        }
        if (owl_ho_timer_ns() - t0 > timeout_ns) {
            owl_ho_st_release_u32(err, 1u);
            return;
        }
    }
}

// ── 探针：逐元素读一段 f16 并归约（量"核从对端显存读"的带宽）──────────
//
// 只服务 `peer_handoff_bench`：`copy_block_at` 走 CE，而**消费者的核**读的是
// BAR1 映射过来的对端显存 —— 两条路径的带宽可能差一个量级，必须分开量。
extern "C" __global__ void owl_ho_bench_read(
    const __half* src, float* out, int n) {
    const int stride = gridDim.x * blockDim.x;
    float acc = 0.f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        const __half2 h = *reinterpret_cast<const __half2*>(src + (i & ~1));
        float2 f = __half22float2(h);
        acc += f.x + f.y;
    }
    __shared__ float red[32];
    // 块内归约（warp + 末级）
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    if ((threadIdx.x & 31) == 0) {
        red[threadIdx.x >> 5] = acc;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = 0.f;
        const int nw = blockDim.x >> 5;
        for (int w = 0; w < nw; ++w) {
            s += red[w];
        }
        atomicAdd(out, s);
    }
}
