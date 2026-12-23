// ============================================================================
// owl 语义算子族 —— **MoE router logits（tiled F32 NT GEMM）**（2026-12-06）
//
// 为什么单独一个核：Qwen4 的 router 权重是 **F32**（[E,H]；F16 会翻转 top-k），
// 原先走 `owl_matmul_nt_f32` —— 一线程一输出的**标量**核：
//   out[r,c] = Σ_p a[r,p]·b[c,p]，每个输出串行读 2048 次全局。
// 实测 T=1024 / E=256 / H=2048：**2.82 ms/层**（61% 的 MoE GPU 时间）。
//
// 本核 = 64×64×16 分块 + shared 复用 + 每线程 4×4 寄存器累加：
//   - A/B 的 k 段各搬一次（float4 载入；越界补 0）；
//   - f32 累加（**不做 TF32**，保持 router 语义）；
//   - 只给 MoE router 用（vision/其它 f32 matmul 仍走原核，数值路径不动）。
//
// **2026-12-09 改：smem 转置成 `[k][row]` + 内层 float4 读**
//   旧版 `as[row][k]`，内层每个 p 要 8 条标量 smem 读（av[4]+bv[4]）才喂
//   16 条 FMA ⇒ ncu 口径下 smem/MIO 是主限（本核 24.6 ms、7 TFLOPS = 20% 峰值）。
//   转置后 av/bv 各一条 `ld.shared.v4`（4 条读 → 2 条），装载改为
//   `ld.global.v4` + 4 条分散 smem 写。**累加序（p 升序）不变 ⇒ 逐位一致**。
//   stride 取 68 float（16 B 对齐 + `4·row` 落不同 bank）。
//
// 契约：`a [m,k] F32` · `b [n,k] F32`（nt）· `out [m,n] F32` · i32 m/k/n。
// grid=(ceil(m/64), ceil(n/64))，block=256，静态 shared 8.7 KiB。
// ============================================================================

#include <cstdint>
#include <cuda_fp16.h>

#define OWL_RMM_BM 64
#define OWL_RMM_BN 64
#define OWL_RMM_BK 16
#define OWL_RMM_THREADS 256
#define OWL_RMM_STRIDE (OWL_RMM_BM + 4)

// ============================================================================
// **MoE router + shared-gate 合流**（2026-12-10）
//
// 动机：decode/verify（m ≤ 8）每层发两次 `owl_matmul_nt_f32`（router [E] +
// shared gate [1]），40 层 = 80 发/步，两次的数据只有权重行不同 —— 合一发，
// 输出末列 = shared gate logit。
//
// **逐位等价**：本核的每一列都走 `matmul.cu` 的 m≤8 分支**同一份**算术
// （warp/输出、`lane*4` 起点、float4 四通道累加、shuffle_xor 16..1 树）；
// 列之间的唯一差别是权重行指针（第 e 列取 `w_sg` 的第 0 行），没有任何
// 跨列共享算术 ⇒ `out[:, 0..e]` 与 router 单发、`out[:, e]` 与 sg 单发
// **逐字节相同**。门 = models `router_sg_logits_matches_two_calls`。
//
// 契约：`a [m,k] F32` · `w_router [e,k] F32` · `w_sg [1,k] F32` ·
//       `out [m,e+1] F32` · i32 m/k/e；**m ≤ 8**（driver 选核时断言）。
// grid = (ceil((e+1)/8), m)，block = 256（8 warp/块，blockIdx.y = token）。
// ============================================================================
extern "C" __global__ void owl_moe_router_sg_f32(
    const float* __restrict__ a,          // [m, k]
    const float* __restrict__ w_router,   // [e, k]
    const float* __restrict__ w_sg,       // [1, k]
    float* __restrict__ out,              // [m, e+1]
    const int m, const int k, const int e) {
    // m > 8 走不到本核（driver pick 断言）；这里只守 blockIdx.y 越界。
    const int tok = (int)blockIdx.y;
    if (tok >= m) return;
    const int n = e + 1;
    const int lane = (int)(threadIdx.x & 31u);
    const int col = (int)(threadIdx.x >> 5) + (int)blockIdx.x * (int)(blockDim.x >> 5);
    if (col >= n) return;
    const float* at = a + (size_t)tok * k;
    const float* brow = (col < e) ? (w_router + (size_t)col * k) : w_sg;
    float acc = 0.0f;
    // 同 `matmul.cu::owl_matmul_nt_f32`：float4 读要求 `k % 4 == 0` 且两指针 16B 对齐；
    // 否则退回纯标量（旧标量尾按 4·lane 步进，`k % 4 != 0` 时会漏元素）。
    const bool vec_ok = (k % 4 == 0) &&
                        ((((size_t)at | (size_t)brow) & 0xF) == 0);
    if (vec_ok) {
        int p = lane * 4;
        for (; p + 4 <= k; p += 32 * 4) {
            const float4 va = *reinterpret_cast<const float4*>(at + p);
            const float4 vb = *reinterpret_cast<const float4*>(brow + p);
            acc += va.x * vb.x + va.y * vb.y + va.z * vb.z + va.w * vb.w;
        }
        for (; p < k; p += 32) acc += at[p] * brow[p];
    } else {
        for (int q = lane; q < k; q += 32) acc += at[q] * brow[q];
    }
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_xor_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) out[(size_t)tok * n + col] = acc;
}

// ============================================================================
// **router + shared-gate（f16 激活版）**（2026-12-10，融合 F7 的第一半）
//
// 动机：`SparseMoe::forward` 已经算出 `x16`，但老的合流核吃 `x32`
// （= cast_f16_f32(x16)）⇒ 多一发 cast + 多读一倍字节。
// 本核直接吃 f16：**逐位等价**，因为 `cast_f16_f32` 是精确提升（无舍入），
// 核内 `__half2float` 得到同一个 f32；归约次序与 `owl_moe_router_sg_f32` 完全一致。
//
// 2026-12-23 几何/串行链优化（逐位不变）：
//   - 旧 grid=(ceil((e+1)/8), m) block=256：每个 token 独立 CTA 扫一遍权重；
//   - 新 grid=(e+1, 1) block=(m*32)：**一 CTA 一输出列**、CTA 内 m 个 warp 各管
//     一个 token。同列权重在 SM L1 只取一次（各 warp 同时读同一 8KB 行），
//     token 维并行度不变；bench T=5 6.50→4.75µs/层（−26.9%，逐 bit 0 差异），
//     T=3 5.80→4.67µs/层（−19.4%）。
//   - 激活改 half2 向量载入（4B 对齐才走，否则标量回退），并按原 p 步长做
//     4 路手动展开：先发 4 组 load，再按 p 升序逐项累加（舍入序严格不变）。
// ============================================================================
extern "C" __global__ void owl_moe_router_sg_f16(
    const __half* __restrict__ a,         // [m, k]（f16 激活）
    const float* __restrict__ w_router,   // [e, k]
    const float* __restrict__ w_sg,       // [1, k]
    float* __restrict__ out,              // [m, e+1]
    const int m, const int k, const int e) {
    const int n = e + 1;
    const int lane = (int)(threadIdx.x & 31u);
    const int tok = (int)(threadIdx.x >> 5);   // 一 warp 一 token；blockDim = m*32
    const int col = (int)blockIdx.x;           // 一 CTA 一输出列
    if (col >= n || tok >= m) return;
    const __half* at = a + (size_t)tok * k;
    const float* brow = (col < e) ? (w_router + (size_t)col * k) : w_sg;
    float acc = 0.0f;
    const bool vec_ok = (k % 4 == 0) && (((size_t)brow & 0xF) == 0)
                        && (((size_t)at & 0x3) == 0);
    if (vec_ok) {
        int p = lane * 4;
        // 4 路展开：load 先发，累加严格按 p0 < p1 < p2 < p3 顺序。
        for (; p + 3 * 128 + 4 <= k; p += 128 * 4) {
            const float4 v0 = *reinterpret_cast<const float4*>(brow + p + 0 * 128);
            const float4 v1 = *reinterpret_cast<const float4*>(brow + p + 1 * 128);
            const float4 v2 = *reinterpret_cast<const float4*>(brow + p + 2 * 128);
            const float4 v3 = *reinterpret_cast<const float4*>(brow + p + 3 * 128);
            const float2 a00 = __half22float2(*reinterpret_cast<const __half2*>(at + p + 0 * 128));
            const float2 a01 = __half22float2(*reinterpret_cast<const __half2*>(at + p + 0 * 128 + 2));
            const float2 a10 = __half22float2(*reinterpret_cast<const __half2*>(at + p + 1 * 128));
            const float2 a11 = __half22float2(*reinterpret_cast<const __half2*>(at + p + 1 * 128 + 2));
            const float2 a20 = __half22float2(*reinterpret_cast<const __half2*>(at + p + 2 * 128));
            const float2 a21 = __half22float2(*reinterpret_cast<const __half2*>(at + p + 2 * 128 + 2));
            const float2 a30 = __half22float2(*reinterpret_cast<const __half2*>(at + p + 3 * 128));
            const float2 a31 = __half22float2(*reinterpret_cast<const __half2*>(at + p + 3 * 128 + 2));
            acc += a00.x * v0.x + a00.y * v0.y + a01.x * v0.z + a01.y * v0.w;
            acc += a10.x * v1.x + a10.y * v1.y + a11.x * v1.z + a11.y * v1.w;
            acc += a20.x * v2.x + a20.y * v2.y + a21.x * v2.z + a21.y * v2.w;
            acc += a30.x * v3.x + a30.y * v3.y + a31.x * v3.z + a31.y * v3.w;
        }
        for (; p + 4 <= k; p += 128) {
            const float4 vb = *reinterpret_cast<const float4*>(brow + p);
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(at + p));
            const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(at + p + 2));
            acc += f0.x * vb.x + f0.y * vb.y + f1.x * vb.z + f1.y * vb.w;
        }
        for (; p < k; p += 32) acc += __half2float(at[p]) * brow[p];
    } else {
        for (int q = lane; q < k; q += 32) acc += __half2float(at[q]) * brow[q];
    }
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_xor_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) out[(size_t)tok * n + col] = acc;
}

extern "C" __global__ void owl_router_matmul_nt_f32(
    const float* __restrict__ a,   // [m, k]
    const float* __restrict__ b,   // [n, k]
    float* __restrict__ out,       // [m, n]
    const int m, const int k, const int n) {
    // 转置布局：as[k][m]，bs[k][n]（float4 读）
    __shared__ float as[OWL_RMM_BK][OWL_RMM_STRIDE];
    __shared__ float bs[OWL_RMM_BK][OWL_RMM_STRIDE];

    const int tid = (int)threadIdx.x;
    const int tx = tid & 15;
    const int ty = tid >> 4;
    const int m0 = (int)blockIdx.x * OWL_RMM_BM;
    const int n0 = (int)blockIdx.y * OWL_RMM_BN;

    // 每线程搬 4 个连续 k（idx = tid*4 → row=idx/16, kcol=idx%16）
    const int lr = (tid * 4) / OWL_RMM_BK;
    const int lc = (tid * 4) % OWL_RMM_BK;
    const int ar = m0 + lr;
    const int br = n0 + lr;

    float acc[4][4] = {};

    for (int k0 = 0; k0 < k; k0 += OWL_RMM_BK) {
        // 4 个连续 k 一次 float4 载入（对齐且不越界时）；否则标量兜底
        const bool va = (ar < m) && (k0 + lc + 3 < k) && (((k0 + lc) & 3) == 0);
        if (va) {
            const float4 v =
                *reinterpret_cast<const float4*>(a + (size_t)ar * k + k0 + lc);
            as[lc + 0][lr] = v.x;
            as[lc + 1][lr] = v.y;
            as[lc + 2][lr] = v.z;
            as[lc + 3][lr] = v.w;
        } else if (ar < m) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int kk = k0 + lc + i;
                as[lc + i][lr] = (kk < k) ? a[(size_t)ar * k + kk] : 0.0f;
            }
        } else {
#pragma unroll
            for (int i = 0; i < 4; ++i) as[lc + i][lr] = 0.0f;
        }
        const bool vb = (br < n) && (k0 + lc + 3 < k) && (((k0 + lc) & 3) == 0);
        if (vb) {
            const float4 v =
                *reinterpret_cast<const float4*>(b + (size_t)br * k + k0 + lc);
            bs[lc + 0][lr] = v.x;
            bs[lc + 1][lr] = v.y;
            bs[lc + 2][lr] = v.z;
            bs[lc + 3][lr] = v.w;
        } else if (br < n) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int kk = k0 + lc + i;
                bs[lc + i][lr] = (kk < k) ? b[(size_t)br * k + kk] : 0.0f;
            }
        } else {
#pragma unroll
            for (int i = 0; i < 4; ++i) bs[lc + i][lr] = 0.0f;
        }
        __syncthreads();

#pragma unroll
        for (int p = 0; p < OWL_RMM_BK; ++p) {
            const float4 av = *reinterpret_cast<const float4*>(&as[p][ty * 4]);
            const float4 bv = *reinterpret_cast<const float4*>(&bs[p][tx * 4]);
            const float a4[4] = {av.x, av.y, av.z, av.w};
            const float b4[4] = {bv.x, bv.y, bv.z, bv.w};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    acc[i][j] = fmaf(a4[i], b4[j], acc[i][j]);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int r = m0 + ty * 4 + i;
        if (r >= m) continue;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int c = n0 + tx * 4 + j;
            if (c < n) out[(size_t)r * n + c] = acc[i][j];
        }
    }
}
