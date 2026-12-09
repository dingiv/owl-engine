// ============================================================================
// **MoE 控制面单发**：router top-k + off + 铺平（2026-12-13）
//
// 输入 logits [T, lstride]（router_sg 已产）；输出 weights/ids（[n]）、off（[E+1]，
// O 槽末位）、disp（[3n]）、inv（[n]）。grid=(T)：每 CTA 复刻
// `owl_moe_router_f32` 的 top-k/softmax/renorm（逐位同），写本行 weights/ids；
// 各 CTA 把 k 个 id 原子加到 `scratch.cnt`，`__threadfence()` 后抢 ticket；
// 第 T 个 CTA（winner）并行搬 cnt → shared、串行前缀写 off、串行 perm 写 disp/inv。
//
// scratch = 调用方的 `TensorOps::zeros([E+1])`（cnt[0..E-1] | ticket[E]；F32 位型，
// 核内按 int 看）。n = T·K ≤ 64（prefill 大 n 回退两发）。
// 逐位约束：top-k tie-break 同 router 核（index 升序）；perm 同 dispatch 核（i 升序）。
// ============================================================================
#include <cuda_fp16.h>

#define RP_MAX_E 1024
#define RP_MAX_K 32
#define RP_BLOCK 256

__device__ __forceinline__ unsigned long long rp_key(float v, int idx) {
    const unsigned int bits = __float_as_uint(v);
    return ((unsigned long long)bits << 32) | (unsigned int)(~idx);
}
__device__ __forceinline__ void rp_unkey(unsigned long long k, float* v, int* idx) {
    *v = __uint_as_float((unsigned int)(k >> 32));
    *idx = ~(int)(unsigned int)k;
}
__device__ __forceinline__ unsigned long long rp_block_max(
    unsigned long long key, int tid, int nthreads, unsigned int* lo, unsigned int* hi) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const unsigned long long o = __shfl_down_sync(0xffffffffu, key, off);
        if (o > key) key = o;
    }
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nwarp = nthreads >> 5;
    if (lane == 0) { lo[warp] = (unsigned int)key; hi[warp] = (unsigned int)(key >> 32); }
    __syncthreads();
    if (warp == 0) {
        unsigned long long k2 = 0ull;
        if (lane < nwarp) k2 = ((unsigned long long)hi[lane] << 32) | lo[lane];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const unsigned long long o = __shfl_down_sync(0xffffffffu, k2, off);
            if (o > k2) k2 = o;
        }
        if (lane == 0) { lo[0] = (unsigned int)k2; hi[0] = (unsigned int)(k2 >> 32); }
    }
    __syncthreads();
    const unsigned long long best = ((unsigned long long)hi[0] << 32) | lo[0];
    __syncthreads();
    return best;
}

extern "C" __global__ void owl_moe_route_plan_f32(
    const float* __restrict__ logits,
    float* __restrict__ weights,   // [n] inout
    float* __restrict__ ids,       // [n] inout
    float* __restrict__ disp,      // [3n] inout
    unsigned* __restrict__ inv,    // [n] inout
    const float* __restrict__ scratch, // [E+1] zeros: cnt | ticket
    float* __restrict__ off,       // [E+1]（O 槽，末位张量）
    const int t, const int e, const int lstride, const int k, const int norm_topk) {
    __shared__ float p[RP_MAX_E];
    __shared__ unsigned char chosen[RP_MAX_E];
    __shared__ float red[RP_BLOCK / 32];
    __shared__ unsigned int lo[32], hi[32];
    __shared__ float sel_val[RP_MAX_K];
    __shared__ int sel_idx[RP_MAX_K];
    __shared__ float sel_sum;
    __shared__ int ticket_old;
    __shared__ int curs[RP_MAX_E];
    __shared__ float s_ids[64], s_w[64];

    const int row = (int)blockIdx.x;
    if (row >= t) return;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nwarp = (int)(blockDim.x >> 5);
    const int n = t * k;
    const float* lg = logits + (size_t)row * (size_t)lstride;
    float* ow = weights + (size_t)row * k;
    float* oi = ids + (size_t)row * k;

    for (int i = tid; i < e; i += (int)blockDim.x) chosen[i] = 0;

    // ① max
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

    // ② p 与总和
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

    // ③ top-k（两层选择：warps 本地 top-k → warp0 归并；E ≤ blockDim 档）
    __shared__ unsigned long long wtop[8][RP_MAX_K];
    if (e <= (int)blockDim.x) {
        unsigned long long key = (tid < e) ? rp_key(p[tid], tid) : 0ull;
        const int nw = (int)(blockDim.x >> 5);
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
            const int nc = nw * k;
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
                float bv;
                int bi;
                rp_unkey(best, &bv, &bi);
                if (lane == 0) {
                    if (bi < 0 || bi >= e) { bv = 0.0f; bi = 0; }
                    sel_val[j] = bv;
                    sel_idx[j] = bi;
                }
            }
        }
    } else {
        // 退化档（E > blockDim）：旧 8 轮 block-max
        for (int j = 0; j < k; ++j) {
            unsigned long long best = 0ull;
            for (int i = tid; i < e; i += (int)blockDim.x) {
                if (chosen[i]) continue;
                const unsigned long long kk = rp_key(p[i], i);
                if (kk > best) best = kk;
            }
            best = rp_block_max(best, tid, (int)blockDim.x, lo, hi);
            float bv;
            int bi;
            rp_unkey(best, &bv, &bi);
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
        if (!(s > 0.0f)) s = 1.0f;
        sel_sum = s;
    }
    __syncthreads();
    for (int j = tid; j < k; j += (int)blockDim.x) {
        ow[j] = sel_val[j] / sel_sum;
        oi[j] = (float)sel_idx[j];
    }

    // ④ 计数 + ticket
    int* sc = (int*)scratch;
    if (tid < k) atomicAdd(&sc[sel_idx[tid]], 1);
    __threadfence();
    __syncthreads();
    if (tid == 0) ticket_old = atomicAdd(&sc[e], 1);
    __syncthreads();
    if (ticket_old != t - 1) return;

    // ⑤ winner：前缀 + 铺平（全在 shared，n ≤ 64）
    for (int i = tid; i < e; i += (int)blockDim.x) p[i] = (float)sc[i];
    for (int i = tid; i < n && i < 64; i += (int)blockDim.x) {
        s_ids[i] = ids[i];
        s_w[i] = weights[i];
    }
    __syncthreads();
    if (tid == 0) {
        int acc = 0;
        for (int i = 0; i < e; ++i) {
            curs[i] = acc;
            off[i] = (float)acc;
            acc += (int)p[i];
        }
        off[e] = (float)acc;
        for (int i = 0; i < n && i < 64; ++i) {
            const int ex = (int)s_ids[i];
            if (ex < 0 || ex >= e) continue;
            const unsigned int pos = (unsigned int)curs[ex]++;
            disp[pos] = (float)(i / k);
            disp[n + pos] = s_w[i];
            disp[2 * n + i] = (float)pos;
            inv[pos] = (unsigned int)i;
        }
    }
}
