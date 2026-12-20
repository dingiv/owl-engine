// ============================================================================
// owl 基础算子族 —— **F16 小 m（1..=8）张量核 GEMM**（2026-12-20）
//
// 动机：Qwen4 GDN 的 `in_proj_qkv`（[8192,2048] F16，m=verify 行数 1..=8）
// 走 cuBLAS 通用 GEMM，实测 47.2µs/发 ≈ 711GB/s，低于 936GB/s 字节地板；
// vLLM Qwen4Exp 的 BF16 skinny GEMM 正是为这类 GDN 投影按 (N,K,M) 调优。
//
// 形态：`y[m, n] = x[m, k] @ w[n, k]^T`（x/w 均 F16，行主序 checkpoint 布局）。
//   - 权重直接进 shared（16B cp.async），无 LUT/反量化/scale；
//   - BN=32 行/tile，BK=64，K 分 4 组；每组 4 warp（各覆盖 n8），
//     m16n8k16 mma.sync f16×f16→f32；K 组末尾 shared f32 定序归约→F16；
//   - 双缓冲 cp.async：B 走 `.cg`（权重流式读一次），A 走 `.ca`（同一批
//     CTA 复用 x）；red 与 as 共用同一 union（K 循环后先屏障再写）；
//   - 静态 shared = 36864 + max(9216, 4096) = 46080B（<48KB 门），
//     512 线程/块，2 blocks/SM（32 warps）。
//
// 契约：k % 256 == 0（BK×GROUPS）、1 <= m <= 8、n >= 1；w/x/out 均 16B 对齐
// （k%256⇒行步长 512B 对齐）。rows 尾部由 n<rows 谓词零填充 + 写回守卫处理。
// ============================================================================

#include <cuda_fp16.h>
#include <cstdint>

__device__ __forceinline__ void owl_f16sm_cp_async_16(
    void* dst, const void* src, bool valid) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t s = (uint32_t)__cvta_generic_to_shared(dst);
    const int sz = valid ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(s), "l"(src), "r"(sz));
#else
    uint4 v = {0, 0, 0, 0};
    if (valid) v = *reinterpret_cast<const uint4*>(src);
    *reinterpret_cast<uint4*>(dst) = v;
#endif
}
__device__ __forceinline__ void owl_f16sm_cp_async_16_ca(
    void* dst, const void* src, bool valid) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t s = (uint32_t)__cvta_generic_to_shared(dst);
    const int sz = valid ? 16 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(s), "l"(src), "r"(sz));
#else
    uint4 v = {0, 0, 0, 0};
    if (valid) v = *reinterpret_cast<const uint4*>(src);
    *reinterpret_cast<uint4*>(dst) = v;
#endif
}
__device__ __forceinline__ void owl_f16sm_cp_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n");
#endif
}
__device__ __forceinline__ void owl_f16sm_cp_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group 0;\n");
#endif
}

#define OWL_F16SM_BN 32
#define OWL_F16SM_GROUPS 4
#define OWL_F16SM_BK 64
#define OWL_F16SM_ASTR (OWL_F16SM_BK + 8)  // 72 halves = 144B = 36 words (bank 错峰)
#define OWL_F16SM_BSTR (OWL_F16SM_BK + 8)

extern "C" __global__ void __launch_bounds__(512, 2)
owl_gemm_f16_smallm_f16(
    const __half* __restrict__ x,   // [m, k]
    const __half* __restrict__ w,   // [n, k]
    __half* __restrict__ y,         // [m, n]
    const int m, const int k, const int n) {
    constexpr int BN = OWL_F16SM_BN;
    constexpr int GROUPS = OWL_F16SM_GROUPS;
    constexpr int BK = OWL_F16SM_BK;
    constexpr int ASTR = OWL_F16SM_ASTR;
    constexpr int BSTR = OWL_F16SM_BSTR;
    constexpr int WPG = BN / 8;             // 4 warps/group
    constexpr int GTHREADS = WPG * 32;      // 128
    __shared__ __half bs[GROUPS][2][BN][BSTR];
    __shared__ union {
        __half as[GROUPS][2][8][ASTR];
        float red[GROUPS][WPG * 64];
    } sr;
    __half (*as)[2][8][ASTR] = sr.as;

    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int grp = warp / WPG;
    const int lw = warp % WPG;
    const int ltid = tid - grp * GTHREADS;
    const int g = lane >> 2;
    const int t4 = lane & 3;
    const int block_n = (int)blockIdx.x * BN;
    const int nchunks = k / BK;
    const int cpg = nchunks / GROUPS;
    const int c_base = grp * cpg;

    auto load = [&](int stage, int k0) {
        const int bchunks = BN * (BK / 8);  // 16B = 8 halves
        for (int idx = ltid; idx < bchunks; idx += GTHREADS) {
            const int r = idx / (BK / 8);
            const int j = idx % (BK / 8);
            const int row = block_n + r;
            const bool ok = row < n;
            const __half* src = ok ? w + (size_t)row * k + k0 + j * 8 : w;
            owl_f16sm_cp_async_16(&bs[grp][stage][r][j * 8], src, ok);
        }
        const int achunks = m * (BK / 8);
        for (int idx = ltid; idx < achunks; idx += GTHREADS) {
            const int t = idx / (BK / 8);
            const int j = idx % (BK / 8);
            owl_f16sm_cp_async_16_ca(&as[grp][stage][t][j * 8],
                                     x + (size_t)t * k + k0 + j * 8, true);
        }
        owl_f16sm_cp_commit();
    };

    load(0, c_base * BK);
    float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
    int stage = 0;
    for (int j = 0; j < cpg; ++j) {
        owl_f16sm_cp_wait();
        asm volatile("bar.sync %0, %1;" :: "r"(grp + 1), "r"(GTHREADS));
        if (j + 1 < cpg) load(stage ^ 1, (c_base + j + 1) * BK);
        for (int kk = 0; kk < BK; kk += 16) {
            const __half* p0 = &bs[grp][stage][lw * 8 + g][kk + 2 * t4];
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(p0);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(p0 + 8);
            uint32_t a0 = 0, a2 = 0;
            if (g < m) {
                a0 = *reinterpret_cast<const uint32_t*>(&as[grp][stage][g][kk + 2 * t4]);
                a2 = *reinterpret_cast<const uint32_t*>(&as[grp][stage][g][kk + 2 * t4 + 8]);
            }
            const uint32_t a1 = 0, a3 = 0;
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
        stage ^= 1;
    }
    // as 与 red 共用同一块 shared：先等所有 warp 读完 as，再写归约槽。
    __syncthreads();
    sr.red[grp][lw * 64 + lane * 2] = c0;
    sr.red[grp][lw * 64 + lane * 2 + 1] = c1;
    __syncthreads();
    if (grp == 0) {
        const int row0 = block_n + lw * 8 + 2 * t4;
        if (g < m) {
            float v0 = sr.red[0][lw * 64 + lane * 2];
            float v1 = sr.red[0][lw * 64 + lane * 2 + 1];
#pragma unroll
            for (int q = 1; q < GROUPS; ++q) {
                v0 += sr.red[q][lw * 64 + lane * 2];
                v1 += sr.red[q][lw * 64 + lane * 2 + 1];
            }
            if (row0 < n) y[(size_t)g * n + row0] = __float2half(v0);
            if (row0 + 1 < n) y[(size_t)g * n + row0 + 1] = __float2half(v1);
        }
    }
}
