// ============================================================================
// owl 语义算子族 —— **CPU 专家行归约入口**（P1 双轨制第一块，2026-12-05）
//
// GPU 的 `combine_entries` 只吃 routed GEMM 的输出 [T*K, H]；CPU 腿算出的
// 冷专家行没有入口。本核把 CPU 行按原 token 权重加回：
//
//   out[t,h] = routed[t,h] + Σ_{i: row[i]==t} w[i] * cpu[i,h]
//
// **权重非零过滤**（2026-12-19）：`row[i]` 对**所有** entry 都写了 token 行
// （GPU entry 也一样），只有 `weight[i]` 能把 CPU entry 区分出来（GPU entry
// 写 0）。旧核只按 `row[i]==t` 选 ⇒ 每层都要把 `entries=16×32` 行 `cpu` 从
// host-mapped 零拷页读一遍（t=5 时 320 KB / 52 µs/层，nsys 实测；只有 1~2
// 条真是 CPU 的）。加 `w != 0` 后只读真正的 CPU 行（~2 行）——
// 数值上逐位不变（0·有限值 = 0），并且把「未初始化 parts 行 × 0 权重」
// 这类 NaN 隐患堵死。
//
// 输入约定：
//   - routed [T,H] F16：GPU routed+shared 之后的行（只读）；
//   - cpu [N,H] F16：CPU 腿产出的 entry 行（dispatch 序，f16 落盘）；
//   - row [N] U32：每个 CPU entry 的 token 行；
//   - weight [N] F32：该 entry 的路由权重（combine 同源）；
//   - out [T,H] F16：新张量，不原地改 routed（图依赖清晰）。
//
// 线程 = (token, hidden 元素)；每个线程只扫 N 个 CPU 行（decode N 很小）。
// ============================================================================
#include <cuda_fp16.h>
#include <cstdint>

extern "C" __global__ void owl_moe_combine_cpu_f16(
    const __half* __restrict__ routed,
    const __half* __restrict__ cpu,
    const unsigned* __restrict__ row,
    const float* __restrict__ weight,
    const unsigned* __restrict__ dep,
    const int n, const int T, const int H,
    __half* __restrict__ out) {
    (void)dep;
    // row/weight 是 host-mapped：每个线程读一遍会变成 2048×n 次 PCIe
    // 标量读（2026-12-13 实测把 CPU 协同拖成串行）。每个 CTA 只读一次到
    // shared，块内复用。
    (void) dep;
    extern __shared__ unsigned char smem[];
    unsigned* srow = reinterpret_cast<unsigned*>(smem);
    float* sw = reinterpret_cast<float*>(srow + n);
    for (int i = (int)threadIdx.x; i < n; i += (int)blockDim.x) {
        srow[i] = row[i];
        sw[i] = weight[i];
    }
    __syncthreads();
    const int t = (int)blockIdx.x;
    const int h = (int)blockIdx.y * (int)blockDim.x + (int)threadIdx.x;
    if (t >= T || h >= H) return;
    float acc = __half2float(routed[(size_t)t * H + h]);
    for (int i = 0; i < n; ++i) {
        if ((int)srow[i] == t && sw[i] != 0.0f) {
            acc += sw[i] * __half2float(cpu[(size_t)i * H + h]);
        }
    }
    out[(size_t)t * H + h] = __float2half(acc);
}

// f32 parts variant: identical combine expression, but the CPU leg writes its
// f32 rows directly (no host-side f16 rounding). Keep the same accumulation
// order: routed + Σ weight*cpu in entry order.
//
// **2026-12-22**：把 wait 合进本核（每 block thread0 自旋 `*done >= *req`）+
// 每线程 8 列向量化（H%8==0 且 16B 对齐；否则标量兜底）。每列算术序逐字不变
// （routed→f16 回读语义由调用方保持：routed 仍是 combine_masked 的 F16 输出）⇒
// 与旧 `cpu_wait` + `combine_cpu_f32` 两发逐位一致。
extern "C" __global__ void owl_moe_combine_cpu_f32(
    const __half* __restrict__ routed,
    const void* __restrict__ dep,
    const float* __restrict__ cpu,
    const unsigned* __restrict__ row,
    const float* __restrict__ weight,
    const unsigned* __restrict__ done,
    const unsigned* __restrict__ req,
    const int n, const int T, const int H,
    __half* __restrict__ out) {
    (void) dep;
    extern __shared__ unsigned char smem[];
    unsigned* srow = reinterpret_cast<unsigned*>(smem);
    float* sw = reinterpret_cast<float*>(srow + n);
    const int tid = (int)threadIdx.x;
    if (tid == 0) {
        volatile const unsigned* d = done;
        volatile const unsigned* r = req;
        const unsigned target = *r;
        while (*d < target) {
            __nanosleep(64);
        }
        __threadfence_system();
    }
    for (int i = tid; i < n; i += (int)blockDim.x) {
        srow[i] = row[i];
        sw[i] = weight[i];
    }
    __syncthreads();
    const int t = (int)blockIdx.x;
    if (t >= T) return;
    // 每线程 4 列（256 线程/块 = 1024 列；H=2048 ⇒ 2×T 个块）：比 8 列档
    // 多一倍块数/在飞访存（host-mapped cpu 行延迟大），且 polling 线程仍少。
    const bool vec_ok = ((H & 3) == 0) &&
                        ((((uintptr_t)routed | (uintptr_t)out) & 7u) == 0u) &&
                        (((uintptr_t)cpu & 15u) == 0u);
    if (vec_ok) {
        const int c0 = ((int)blockIdx.y * (int)blockDim.x + tid) * 4;
        if (c0 >= H) return;
        float acc[4];
        const uint2 rv = *reinterpret_cast<const uint2*>(routed + (size_t)t * H + c0);
        const __half* rh = reinterpret_cast<const __half*>(&rv);
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[e] = __half2float(rh[e]);
        for (int i = 0; i < n; ++i) {
            if ((int)srow[i] == t && sw[i] != 0.0f) {
                const float w = sw[i];
                const float4 a = *reinterpret_cast<const float4*>(cpu + (size_t)i * H + c0);
                acc[0] += w * a.x;
                acc[1] += w * a.y;
                acc[2] += w * a.z;
                acc[3] += w * a.w;
            }
        }
        uint2 ov;
        __half* oh = reinterpret_cast<__half*>(&ov);
#pragma unroll
        for (int e = 0; e < 4; ++e) oh[e] = __float2half(acc[e]);
        *reinterpret_cast<uint2*>(out + (size_t)t * H + c0) = ov;
    } else {
        for (int c = (int)blockIdx.y * (int)blockDim.x + tid; c < H;
             c += (int)blockDim.x * (int)gridDim.y) {
            float acc = __half2float(routed[(size_t)t * H + c]);
            for (int i = 0; i < n; ++i) {
                if ((int)srow[i] == t && sw[i] != 0.0f) {
                    acc += sw[i] * cpu[(size_t)i * H + c];
                }
            }
            out[(size_t)t * H + c] = __float2half(acc);
        }
    }
}
