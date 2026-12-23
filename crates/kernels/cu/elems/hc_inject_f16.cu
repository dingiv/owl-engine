// ============================================================================
// owl 语义算子族 —— **Qwen4 Hyper-Connection injection 融合**（2026-12-06）
//
// 溯源 / 设计来源：
//   Strata `engine/include/strata/kernels/gr.hpp` +
//   `engine/src/kernels/cuda/fused_gr.cu`（MIT）的 `gr_read` inject 段：
//   每个 stream 一个块，对 **整条** `w_inject[c] · concat(xn[0..HC])`
//   做归约，再 `2·sigmoid(dot/HC)` 广播到该 stream 的 [T,H]。
//   本文件是 owl Qwen4 几何（H=2048 / HC=4 / F16）的改写，不复制 Strata 源码。
//
// 旧链（每 HC）：
//   4×matmul_nt_f16  + 4×scale + 4×sigmoid + 4×scale + 4×head_gate_expand
// 新链：
//   1 发本核 → out [HC,T,H]；调用方按 stream 做 zero-copy slice_view。
//
// 语义（HF `Qwen4ExpTextGatedResidual` 同式）：
//   out[c,t] = 2 · sigmoid( (Σ_{s,i} xn[s,t,i] · w[c, s*H+i]) / HC )
//   —— **每 (c,token) 只一个标量**（2026-12-09 改）：旧版把它广播成
//   [HC,T,H] 的 16.8 MB 平面（本核 25.7 ms 的绝大部分），而消费者
//   `hc_combine4` 只需要「该 token 的标量」⇒ 改成 [HC,T]，广播交给消费者
//   在寄存器里做（少写 16.8 MB + 少读 16.8 MB）。
//   —— 同一刀把 **4 个 c 收进同一个 CTA**（2026-12-09 第二刀）：旧版 grid=(T,HC)
//   让每个 (token,c) 都把整条 [HC*H] 输入重读一遍 ⇒ 输入被读 HC 遍；
//   现在每 token 一个 CTA、4 个累加器并进，输入只读 1 遍（prefill 频率带宽
//   账：每发 128 MB → 32 MB）。逐 c 的累加序（s 外层、i 内层、warp 归约
//   0..nw）与旧版**逐位一致**。
// 其中 w 是 `[HC, HC*H]`，第 c 行是**整条** normed 输入的 inject 权重；
// 每个 c 的输出只取决于该行，不取 xn[c] 单条。
// ============================================================================

#include <cuda_fp16.h>

struct OwlHcQ81Block {
    __half2 ds;
    int8_t qs[32];
};

__device__ __forceinline__ float owl_hc_warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, off);
    }
    return v;
}

extern "C" __global__ void owl_hc_inject_f16(
    const __half* __restrict__ xn,  // [T, HC*H]（拼接缓冲；流 s 的列段 = s*H）
    const __half* __restrict__ w,   // [HC, HC*H]
    size_t t, size_t h, size_t hc,
    __half* __restrict__ out) {     // [HC,T]（每 (c,token) 一个标量）
    const size_t token = blockIdx.x;
    if (token >= t) return;
    // 结构前提：融合臂只在 hc==4 时被选中（`HyperConnection::mix` 的 `fuse`），
    // 且下面对 4 个 c 是编译期展开 ⇒ hc≠4 必须响亮拒（否则静默少算/越界）。
    if (hc != 4) __trap();

    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const size_t nvec = h & ~(size_t)7;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const __half* xrow = xn + token * hc * h;
    for (size_t s = 0; s < hc; ++s) {
        const __half* x = xrow + s * h;
        const __half* ws = w + s * h;   // c=0 的该列段；c>0 按 c*hc*h 偏移
        const bool aligned =
            ((((unsigned long long)x | (unsigned long long)ws) & 15ull) == 0ull);
        if (aligned) {
            for (size_t i = (size_t)tid * 8; i < nvec; i += (size_t)blockDim.x * 8) {
                const uint4 vx = *reinterpret_cast<const uint4*>(x + i);
                const __half* hx = reinterpret_cast<const __half*>(&vx);
                uint4 vw[4];
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    vw[c] = *reinterpret_cast<const uint4*>(ws + (size_t)c * hc * h + i);
                }
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const float xv = __half2float(hx[e]);
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        const __half* hw = reinterpret_cast<const __half*>(&vw[c]);
                        acc[c] = fmaf(xv, __half2float(hw[e]), acc[c]);
                    }
                }
            }
            for (size_t i = nvec + (size_t)tid; i < h; i += (size_t)blockDim.x) {
                const float xv = __half2float(x[i]);
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    acc[c] = fmaf(xv, __half2float(ws[(size_t)c * hc * h + i]), acc[c]);
                }
            }
        } else {
            for (size_t i = (size_t)tid; i < h; i += (size_t)blockDim.x) {
                const float xv = __half2float(x[i]);
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    acc[c] = fmaf(xv, __half2float(ws[(size_t)c * hc * h + i]), acc[c]);
                }
            }
        }
    }

    __shared__ float red[4][32];
    const int nw = ((int)blockDim.x + 31) >> 5;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        acc[c] = owl_hc_warp_sum(acc[c]);
        if (lane == 0) red[c][warp] = acc[c];
    }
    __syncthreads();
    if (tid == 0) {
        const float inv = 1.0f / (float)hc;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            float sum = 0.0f;
            for (int i = 0; i < nw; ++i) sum += red[c][i];
            out[(size_t)c * t + token] = __float2half(2.0f / (1.0f + __expf(-sum * inv)));
        }
    }
}

// ============================================================================
// `owl_hc_mix_gate_f16` —— HC mix 的 gate/mean 融合（2026-12-05）
//
//   out[t,d] = (1/HC) · Σ_c xn[c,t,d] · sigmoid(up[t,c*H+d])
//
// 旧链：4×narrow + 4×sigmoid_gate_mul + 3×add + 1×scale（11 节点/HC）。
// 本核一发；up 是 `[T, HC*H]` 行主序，stream c 的列段 = c*H。
// ============================================================================
// **列段切分**（2026-12-08）：本核纯 elementwise（每个输出 d 只跨 c 求和），
// 旧形态 grid=(T,1) 一 CTA 一 token ⇒ Qwen4 decode（T=5、H=2048）只有 5 个 CTA，
// 82 SM 里 77 个空转（实测 4.2 µs/发 × 81 发/步 = 0.34 ms/步）。改成
// grid=(T, ceil(H/HC_MIX_COL)) ⇒ 每 token 4~8 个 CTA；c 的求和序不变 ⇒ **逐位一致**。
#ifndef HC_MIX_COL
#define HC_MIX_COL 512
#endif
// mix+inject 合流核的列段：**一列一线程**（2026-12-10）。
// 旧 8 列/线程 + 512 列/CTA ⇒ H=2048 时每 token 只有 64 个活跃线程
// （4 CTA × 64），全图仅 ~40 warp；本档 256 列/CTA、256 线程全活，
// 每 token 8 CTA ⇒ 320 warp。每 d 的 c 求和序/舍入点不变 ⇒ 逐位一致。
#ifndef HC_MIX_INJ_COL
#define HC_MIX_INJ_COL 128
#endif

extern "C" __global__ void __launch_bounds__(128) owl_hc_mix_gate_f16(
    const __half* __restrict__ xn,  // [T, HC*H]（拼接缓冲）
    const __half* __restrict__ up,  // [T, HC*H]
    size_t t, size_t h, size_t hc,
    __half* __restrict__ out) {     // [T,H]
    const size_t token = blockIdx.x;
    if (token >= t) return;
    const __half* u = up + token * hc * h;
    const size_t d0 = (size_t)blockIdx.y * HC_MIX_COL;
    if (d0 >= h) return;
    size_t d1 = d0 + HC_MIX_COL;
    if (d1 > h) d1 = h;
    const size_t nvec = d1 & ~(size_t)7;   // 本段的 8 对齐上界
    const int tid = (int)threadIdx.x;
    const int nthreads = (int)blockDim.x;
    const float inv = 1.0f / (float)hc;
    for (size_t d = d0 + (size_t)tid * 8; d < nvec; d += (size_t)nthreads * 8) {
        float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        // **4 路载入先并发发出**（2026-12-08）：旧写法 `for c < hc` 是运行期界，
        // 编译器不能展开 ⇒ 4 次**串行依赖**的全局载入（每次 ~L2 延迟），
        // 实测这是本核 3.8 µs/发 的主因（20 CTA 也只快 9%）。这里把 4 路
        // xn/up 一次性装进寄存器再累加，MLP 从 1 变 8。
        const __half* bx0 = xn + token * hc * h + d;
        const __half* bu0 = u + d;
        uint4 vx[4], vu[4];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const bool ok = (size_t)c < hc;
            vx[c] = ok ? *reinterpret_cast<const uint4*>(bx0 + (size_t)c * h)
                       : make_uint4(0, 0, 0, 0);
            vu[c] = ok ? *reinterpret_cast<const uint4*>(bu0 + (size_t)c * h)
                       : make_uint4(0, 0, 0, 0);
        }
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const __half* hx = reinterpret_cast<const __half*>(&vx[c]);
            const __half* hu = reinterpret_cast<const __half*>(&vu[c]);
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float g = 1.0f / (1.0f + __expf(-__half2float(hu[e])));
                acc[e] = fmaf(__half2float(hx[e]), g, acc[e]);
            }
        }
        __half* dst = out + token * h + d;
#pragma unroll
        for (int e = 0; e < 8; ++e) dst[e] = __float2half(acc[e] * inv);
    }
    for (size_t d = (nvec > d0 ? nvec : d0) + (size_t)tid; d < d1; d += (size_t)nthreads) {
        float acc = 0.0f;
        for (size_t c = 0; c < hc && c < 4; ++c) {
            const float g = 1.0f / (1.0f + __expf(-__half2float(u[c * h + d])));
            acc = fmaf(__half2float(xn[token * hc * h + c * h + d]), g, acc);
        }
        out[token * h + d] = __float2half(acc * inv);
    }
}

// ============================================================================
// `owl_hc_mix_gate_inject_f16` —— mix_gate + inject 合流（2026-12-09）
//
//   out[t,d]      = (1/HC)·Σ_c xn[c,t,d]·σ(up[t,c*H+d])          （全部 CTA）
//   inj[c,t]      = 2·σ( (Σ_{s,i} xn[s,t,i]·w[c,s*H+i]) / HC )   （仅 segment 0）
//
// 两段都用**与旧核逐位相同的归约树**：
//   - mix 段：每个 d 只跨 c 求和，c 序固定（与 `owl_hc_mix_gate_f16` 同式）；
//   - inject 段：s 外层、i 内层、warp 0..nw 归约（与 `owl_hc_inject_f16` 同式），
//     **block 必须 256**（旧 inject 的 blockDim 进公式）。
// 结果：mix_gate + inject 两发 → 一发；inject 不再单独读整条 normed。
// ============================================================================
template <bool QUANT>
__device__ __forceinline__ void owl_hc_mix_gate_inject_body(
    const __half* __restrict__ xn,   // [T, HC*H]
    const __half* __restrict__ up,   // [T, HC*H]
    const __half* __restrict__ w,    // [HC, HC*H]（inject 权重）
    __half* __restrict__ inj,        // [HC, T]（inout；仅 segment 0 写）
    void* __restrict__ xq_out,       // QUANT 档：q8_1 [T, H/32*36]；否则忽略
    size_t t, size_t h, size_t hc,
    __half* __restrict__ out) {      // [T, H]
    const size_t token = blockIdx.x;
    if (token >= t) return;
    if (hc != 4) __trap();
    __shared__ float red[4][32];

    // ---- mix gate 段（与 owl_hc_mix_gate_f16 逐位同式）----
    // decode/verify（T≤16）：一列一线程，128 列/CTA（64 CTA@H=2048，铺满 SM）；
    // prefill（T>16）：保留旧 **8 列/线程 / 512 列/CTA** 的向量路径
    // （大批 token 时 CTA 已足够多，uint4 合并读更省指令）。
    // 两条路的每个 d 都只跨 c 顺序求和，舍入点相同 ⇒ 逐位一致。
    const __half* u = up + token * hc * h;
    const size_t col = (t > 16) ? 512 : HC_MIX_INJ_COL;
    const size_t n_mix = (h + col - 1) / col;
    // 2026-12-22：inject 从 y=0..3（同时还要做 mix）挪到独立 y 段
    // `y = n_mix .. n_mix+hc`，mix 与 inject 并行；每 d/c 的归约树不变 ⇒ 逐位仍同。
    // 直接按旧 geometry 调内核（grid.y == n_mix）的合成测试保持旧语义。
    const bool split_inj = (size_t)gridDim.y == n_mix + hc;
    const size_t d0 = (split_inj && (size_t)blockIdx.y >= n_mix)
        ? h
        : (size_t)blockIdx.y * col;
    if (d0 < h) {
        size_t d1 = d0 + col;
        if (d1 > h) d1 = h;
        const int tid = (int)threadIdx.x;
        const int nthreads = (int)blockDim.x;
        const float inv = 1.0f / (float)hc;
        if (t > 16) {
            const size_t nvec = d1 & ~(size_t)7;
            for (size_t d = d0 + (size_t)tid * 8; d < nvec; d += (size_t)nthreads * 8) {
                float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                const __half* bx0 = xn + token * hc * h + d;
                const __half* bu0 = u + d;
                uint4 vx[4], vu[4];
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    vx[c] = *reinterpret_cast<const uint4*>(bx0 + (size_t)c * h);
                    vu[c] = *reinterpret_cast<const uint4*>(bu0 + (size_t)c * h);
                }
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const __half* hx = reinterpret_cast<const __half*>(&vx[c]);
                    const __half* hu = reinterpret_cast<const __half*>(&vu[c]);
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const float g = 1.0f / (1.0f + __expf(-__half2float(hu[e])));
                        acc[e] = fmaf(__half2float(hx[e]), g, acc[e]);
                    }
                }
                __half* dst = out + token * h + d;
#pragma unroll
                for (int e = 0; e < 8; ++e) dst[e] = __float2half(acc[e] * inv);
            }
            for (size_t d = (nvec > d0 ? nvec : d0) + (size_t)tid; d < d1;
                 d += (size_t)nthreads) {
                float acc = 0.0f;
                for (size_t c = 0; c < hc && c < 4; ++c) {
                    const float g = 1.0f / (1.0f + __expf(-__half2float(u[c * h + d])));
                    acc = fmaf(__half2float(xn[token * hc * h + c * h + d]), g, acc);
                }
                out[token * h + d] = __float2half(acc * inv);
            }
        } else {
            for (size_t d = d0 + (size_t)tid; d < d1; d += (size_t)nthreads) {
                float acc = 0.0f;
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const float g =
                        1.0f / (1.0f + __expf(-__half2float(u[(size_t)c * h + d])));
                    acc = fmaf(__half2float(xn[token * hc * h + (size_t)c * h + d]), g,
                               acc);
                }
                const __half oh = __float2half(acc * inv);
                out[token * h + d] = oh;
                if constexpr (QUANT) {
                    if (xq_out != nullptr) {
                        const float xi = __half2float(oh);
                        float amax = fabsf(xi);
                        float sum = xi;
#pragma unroll
                        for (int off = 16; off > 0; off >>= 1) {
                            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off, 32));
                            sum += __shfl_xor_sync(0xffffffffu, sum, off, 32);
                        }
                        const float dq = amax / 127.0f;
                        const int8_t q = amax == 0.0f ? 0 : (int8_t) roundf(xi / dq);
                        OwlHcQ81Block* y = reinterpret_cast<OwlHcQ81Block*>(xq_out) +
                                           token * (h / 32) + (d >> 5);
                        y->qs[d & 31] = q;
                        if ((d & 31) == 0) {
                            y->ds.x = __float2half(dq);
                            y->ds.y = __float2half(sum);
                        }
                    }
                }
            }
        }
    }

    // ---- inject 段（与 owl_hc_inject_f16 逐位同式，block=256）----
    // **按 c 分 CTA**（2026-12-22）：旧实现只在 segment 0 的 CTA 里串行算 4 个
    // c（每个 token 仅 1 个 CTA ⇒ T=4 只有 4 CTA 读 inject 权重，80 发/轮 ×
    // 5µs）。grid.y ≥ hc 时让 segment y=c 各算自己的 c（同一 per-thread fma
    // 序、同一 warp/跨 warp 归约树 ⇒ 逐位不变）；小 h（grid.y<hc）回退旧路。
    const int tid_i = (int)threadIdx.x;
    const int lane_i = tid_i & 31;
    const int warp_i = tid_i >> 5;
    const int nw_i = ((int)blockDim.x + 31) >> 5;
    // inj_ci >= 0：本 CTA 负责 inject[ci]；-1：split 档的纯 mix CTA（做完就退）；
    // -2：旧小 h fallback（y=0 串行 4 个 c）。
    int inj_ci = -2;
    if (split_inj) {
        inj_ci = (size_t)blockIdx.y >= n_mix
            ? (int)((size_t)blockIdx.y - n_mix)
            : -1;
    } else if ((int)gridDim.y >= (int)hc) {
        inj_ci = (int)blockIdx.y;
    }
    if (inj_ci >= 0) {
        const int ci = inj_ci;
        if (ci >= (int)hc) return;
        const size_t nvec_i = h & ~(size_t)7;
        float acc = 0.0f;
        const __half* xrow = xn + token * hc * h;
        const __half* wbase = w + (size_t)ci * hc * h;
        for (size_t s = 0; s < hc; ++s) {
            const __half* x = xrow + s * h;
            const __half* ws = wbase + s * h;
            const bool aligned =
                ((((unsigned long long)x | (unsigned long long)ws) & 15ull) == 0ull);
            if (aligned) {
                for (size_t i = (size_t)tid_i * 8; i < nvec_i;
                     i += (size_t)blockDim.x * 8) {
                    const uint4 vx = *reinterpret_cast<const uint4*>(x + i);
                    const uint4 vw = *reinterpret_cast<const uint4*>(ws + i);
                    const __half* hx = reinterpret_cast<const __half*>(&vx);
                    const __half* hw = reinterpret_cast<const __half*>(&vw);
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        acc = fmaf(__half2float(hx[e]), __half2float(hw[e]), acc);
                    }
                }
                for (size_t i = nvec_i + (size_t)tid_i; i < h; i += (size_t)blockDim.x) {
                    acc = fmaf(__half2float(x[i]), __half2float(ws[i]), acc);
                }
            } else {
                for (size_t i = (size_t)tid_i; i < h; i += (size_t)blockDim.x) {
                    acc = fmaf(__half2float(x[i]), __half2float(ws[i]), acc);
                }
            }
        }
        acc = owl_hc_warp_sum(acc);
        if (lane_i == 0) red[0][warp_i] = acc;
        __syncthreads();
        if (tid_i == 0) {
            float sum = 0.0f;
            for (int i = 0; i < nw_i; ++i) sum += red[0][i];
            const float inv = 1.0f / (float)hc;
            inj[(size_t)ci * t + token] =
                __float2half(2.0f / (1.0f + __expf(-sum * inv)));
        }
        return;
    }
    if (inj_ci == -1) return;
    if (blockIdx.y != 0) return;
    const int tid = tid_i;
    const int lane = lane_i;
    const int warp = warp_i;
    const size_t nvec_i = h & ~(size_t)7;
    float acc4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const __half* xrow = xn + token * hc * h;
    for (size_t s = 0; s < hc; ++s) {
        const __half* x = xrow + s * h;
        const __half* ws = w + s * h;
        const bool aligned =
            ((((unsigned long long)x | (unsigned long long)ws) & 15ull) == 0ull);
        if (aligned) {
            for (size_t i = (size_t)tid * 8; i < nvec_i; i += (size_t)blockDim.x * 8) {
                const uint4 vx = *reinterpret_cast<const uint4*>(x + i);
                const __half* hx = reinterpret_cast<const __half*>(&vx);
                uint4 vw[4];
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    vw[c] = *reinterpret_cast<const uint4*>(ws + (size_t)c * hc * h + i);
                }
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const float xv = __half2float(hx[e]);
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        const __half* hw = reinterpret_cast<const __half*>(&vw[c]);
                        acc4[c] = fmaf(xv, __half2float(hw[e]), acc4[c]);
                    }
                }
            }
            for (size_t i = nvec_i + (size_t)tid; i < h; i += (size_t)blockDim.x) {
                const float xv = __half2float(x[i]);
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    acc4[c] = fmaf(xv, __half2float(ws[(size_t)c * hc * h + i]), acc4[c]);
                }
            }
        } else {
            for (size_t i = (size_t)tid; i < h; i += (size_t)blockDim.x) {
                const float xv = __half2float(x[i]);
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    acc4[c] = fmaf(xv, __half2float(ws[(size_t)c * hc * h + i]), acc4[c]);
                }
            }
        }
    }
    const int nw = nw_i;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        acc4[c] = owl_hc_warp_sum(acc4[c]);
        if (lane == 0) red[c][warp] = acc4[c];
    }
    __syncthreads();
    if (tid == 0) {
        const float inv = 1.0f / (float)hc;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            float sum = 0.0f;
            for (int i = 0; i < nw; ++i) sum += red[c][i];
            inj[(size_t)c * t + token] = __float2half(2.0f / (1.0f + __expf(-sum * inv)));
        }
    }

}

extern "C" __global__ void __launch_bounds__(256) owl_hc_mix_gate_inject_f16(
    const __half* __restrict__ xn, const __half* __restrict__ up,
    const __half* __restrict__ w, __half* __restrict__ inj,
    size_t t, size_t h, size_t hc, __half* __restrict__ out) {
    owl_hc_mix_gate_inject_body<false>(xn, up, w, inj, nullptr, t, h, hc, out);
}

extern "C" __global__ void __launch_bounds__(256) owl_hc_mix_gate_inject_quant_f16(
    const __half* __restrict__ xn, const __half* __restrict__ up,
    const __half* __restrict__ w, __half* __restrict__ inj,
    void* __restrict__ xq, size_t t, size_t h, size_t hc,
    __half* __restrict__ out) {
    owl_hc_mix_gate_inject_body<true>(xn, up, w, inj, xq, t, h, hc, out);
}
