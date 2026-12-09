#include <cuda_fp16.h>
// **Strata 形状照抄**（q4_gemv.cu::k_s8_split）：down 的 W4A16 GEMV，
// **一行一 warp、4 行/block、NT token 共享同一次权重读**（grid = rows/4 × E）。
// 现有 gud_body 是 64 CTA/专家 × 32 行 ⇒ 1536 CTA、k 只有 2 tile，ncu 判延迟/占用界；
// 本核把 CTA 数 ×8（512/专家），每 warp 只走自己那行的 256B 权重。
// 算术：`h = f16((q−zp)·s)`（一次 f16 舍入）、`prod = f32(h)·f32(x)`、
// 逐 k 升序累加、lane 内 16 个一组、warp shfl 树归约 ⇒ 与 mma 版仅**求和次序**不同。
typedef unsigned int u32;
typedef unsigned short u16;

__device__ __forceinline__ float bf16_to_f(u16 b) {
    return __uint_as_float((u32)b << 16);
}

template <int NT>
__device__ __forceinline__ void rowwarp_body(
    const __half* __restrict__ x,      // [n, cols]（dispatch 序的 act）
    const float* __restrict__ off,     // [E+1]
    const unsigned char* __restrict__ w,  // [E*rows, cols/2]
    const u16* __restrict__ s,         // [E*rows, groups] bf16
    const u32* __restrict__ zp,        // [E*rows/8, groups]
    const int n, const int rows, const int cols, const int groups, const int e,
    const float* __restrict__ expert_ids, const int use_ids,
    __half* __restrict__ y) {
    const int ex = use_ids ? (int)expert_ids[blockIdx.y] : (int)blockIdx.y;
    const int start = (int)off[ex], end = (int)off[ex + 1];
    if (start >= end || start >= n) return;
    const int stop = end < n ? end : n;
    const int warp = (int)threadIdx.x >> 5, lane = (int)threadIdx.x & 31;
    const int row = (int)blockIdx.x * 4 + warp;
    if (row >= rows) return;
    const unsigned char* qr = w + (size_t)ex * rows * (cols / 2) + (size_t)row * (cols / 2);
    const u16* sr = s + ((size_t)ex * rows + row) * groups;
    const u32* zr = zp + ((size_t)ex * ((rows + 7) / 8) + (row >> 3)) * groups;
    const int lane_g = lane & 15, half = lane >> 4;   // 16 个 lane 组 × 2 半
    const int grp16 = half * 16;                       // 组内偏移（元素）
    for (int m = start; m < stop; m += NT) {
        const int cnt = stop - m < NT ? stop - m : NT;
        float acc[NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
        for (int g = lane_g; g < groups; g += 16) {
            const float sc = bf16_to_f(sr[g]);
            const int zpv = (int)((zr[g] >> (4 * (row & 7))) & 0xFu);
            const unsigned char* q8 = qr + g * 16 + half * 8;   // 16 nibbles = 8 B
            const uint2 raw = *reinterpret_cast<const uint2*>(q8);
            const u32 ww[2] = {raw.x, raw.y};
            const float qv[16] = {
                (float)((ww[0] & 0xF) - zpv), (float)(((ww[0] >> 4) & 0xF) - zpv),
                (float)(((ww[0] >> 8) & 0xF) - zpv), (float)(((ww[0] >> 12) & 0xF) - zpv),
                (float)(((ww[0] >> 16) & 0xF) - zpv), (float)(((ww[0] >> 20) & 0xF) - zpv),
                (float)(((ww[0] >> 24) & 0xF) - zpv), (float)(((ww[0] >> 28) & 0xF) - zpv),
                (float)((ww[1] & 0xF) - zpv), (float)(((ww[1] >> 4) & 0xF) - zpv),
                (float)(((ww[1] >> 8) & 0xF) - zpv), (float)(((ww[1] >> 12) & 0xF) - zpv),
                (float)(((ww[1] >> 16) & 0xF) - zpv), (float)(((ww[1] >> 20) & 0xF) - zpv),
                (float)(((ww[1] >> 24) & 0xF) - zpv), (float)(((ww[1] >> 28) & 0xF) - zpv)};
            float hv[16];
#pragma unroll
            for (int j = 0; j < 16; ++j) hv[j] = __half2float(__float2half_rn(qv[j] * sc));
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (t >= cnt) break;
                const __half* xt = x + (size_t)(m + t) * cols + g * 32 + grp16;
                float dot = 0.0f;
                for (int j = 0; j < 16; ++j) dot += hv[j] * __half2float(xt[j]);
                acc[t] += dot;
            }
        }
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            float a = acc[t];
#pragma unroll
            for (int off2 = 16; off2 >= 1; off2 >>= 1) a += __shfl_xor_sync(0xFFFFFFFFu, a, off2);
            if (lane == 0 && t < cnt) y[(size_t)(m + t) * rows + row] = __float2half(a);
        }
    }
}

extern "C" __global__ void __launch_bounds__(128) owl_moe_down_rowwarp8_f16(
    const __half* __restrict__ x, const float* __restrict__ off,
    const unsigned char* __restrict__ w, const u16* __restrict__ s,
    const u32* __restrict__ zp, const int n, const int rows, const int cols,
    const int groups, const int e, const float* __restrict__ expert_ids,
    const int use_ids, __half* __restrict__ y) {
    rowwarp_body<8>(x, off, w, s, zp, n, rows, cols, groups, e, expert_ids, use_ids, y);
}
