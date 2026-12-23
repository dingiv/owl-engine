// ============================================================================
// **Q8_0 PAIR MMVQ（照抄 Strata native_mmvq_pair / native_mmvq_multi_kernel 的
// exact layout：NW=4, ROWS=1, NCOLS=4, PAIR=true）** —— bench-first，未接生产。
//
// 来源：Strata `engine/src/kernels/cuda/native_mmvq.cu`（MIT；上游 llama.cpp
// 3cf03257 的 mmvq.cu/vecdotq），这里只保留 Q8_0 + NCOLS=4 + 单行/块的最小路径：
//   * grid = 2*n_out（前 n_out 块算 w1，后 n_out 块算 w2），block = (32,4)
//   * 每块 1 行权重、4 个 token 列共用一次权重解码（PAIR 只省一次发射/让
//     两张同形矩阵同时铺满 SM，不省权重字节）
//   * 每线程按 kbx = tid/4 起步、步长 BPI=32；块内 4 线程各读 8 个 q8 权重字节
//     做 dp4a，行内 32 lane warp_sum，跨 4 warp 经 smem partial 相加。
// 输出 f32（Strata 原语义）；后续接生产时再在 epilogue 写 f16。
// ============================================================================
#include <cuda_fp16.h>
#include <cstdint>

struct OwlQ80Block {
    __half d;
    int8_t qs[32];
};
struct OwlQ81Block {
    __half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(OwlQ80Block) == 34 && alignof(OwlQ80Block) == 2);
static_assert(sizeof(OwlQ81Block) == 36 && alignof(OwlQ81Block) == 4);

__device__ __forceinline__ int owl_mmvq_load_int_b2(const void * ptr, int i32) {
    const auto * x = static_cast<const uint16_t *>(ptr);
    int value = x[2 * i32] << 0;
    value |= x[2 * i32 + 1] << 16;
    return value;
}

__device__ __forceinline__ float owl_mmvq_warp_sum(float x) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        x += __shfl_xor_sync(0xffffffffu, x, offset, 32);
    }
    return x;
}

extern "C" __global__ __launch_bounds__(128, 4) void owl_gguf_q8_0_pair_m4_f32(
    const void * __restrict__ w1, const void * __restrict__ w2,
    const void * __restrict__ xq, float * __restrict__ y1, float * __restrict__ y2,
    int n_in, int n_out) {
    constexpr int NCOLS = 4;
    constexpr int WARP = 32;
    constexpr int T = 4;      // threads per q8_0 block
    constexpr int BPI = 32;   // blocks per iteration = 2 * 4 * 32 / 8

    int bxi = int(blockIdx.x);
    const OwlQ80Block * w = static_cast<const OwlQ80Block *>(w1);
    float * y = y1;
    if (bxi >= n_out) {
        bxi -= n_out;
        w = static_cast<const OwlQ80Block *>(w2);
        y = y2;
    }
    const int row0 = bxi;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int blocks_per_row = n_in / 32;
    const int x_stride = n_in / 32;
    const int kqs = 2 * (tid % 4);
    float tmp[NCOLS] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int kbx = tid / T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx;
        const OwlQ80Block * wb = w + std::size_t(row0) * blocks_per_row + kbx;
        const int v0 = owl_mmvq_load_int_b2(wb->qs, kqs);
        const int v1 = owl_mmvq_load_int_b2(wb->qs, kqs + 1);
        const float d0 = __half2float(wb->d);
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) {
            const OwlQ81Block * xb = static_cast<const OwlQ81Block *>(xq)
                + std::size_t(j) * x_stride + kby;
            const int * u = reinterpret_cast<const int *>(xb->qs);
            int sumi = 0;
            sumi = __dp4a(v0, u[kqs], sumi);
            sumi = __dp4a(v1, u[kqs + 1], sumi);
            const float d1 = __low2float(xb->ds);
            tmp[j] += d0 * d1 * float(sumi);
        }
    }

    __shared__ float partial[3][NCOLS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) {
            partial[threadIdx.y - 1][j][threadIdx.x] = tmp[j];
        }
    }
    __syncthreads();
    if (threadIdx.y > 0) {
        return;
    }
#pragma unroll
    for (int j = 0; j < NCOLS; ++j) {
#pragma unroll
        for (int l = 0; l < 3; ++l) {
            tmp[j] += partial[l][j][threadIdx.x];
        }
        tmp[j] = owl_mmvq_warp_sum(tmp[j]);
        if (threadIdx.x == 0) {
            y[std::size_t(j) * n_out + row0] = tmp[j];
        }
    }
}

// 生产接线版：输出 F16 arena（与 owl `owl_mmq2_grp2_q8_0_j8` 同布局：
// out[(z*m + j)*ld_dst + i]），参数槽同 group2 (`w0,w1,xq,out,n,m,k,ld_dst`)。
// m 固定 4（models 侧 gate 已验证），PAIR 的 z 由 blockIdx.x >= n 切换。
extern "C" __global__ __launch_bounds__(128, 4) void owl_gguf_q8_0_pair_m4_f16(
    const void * __restrict__ w0, const void * __restrict__ w1,
    const void * __restrict__ xq, __half * __restrict__ out,
    int n, int m, int k, int ld_dst) {
    constexpr int NCOLS = 4;
    constexpr int WARP = 32;
    constexpr int T = 4;
    constexpr int BPI = 32;

    const int bxi = int(blockIdx.x);
    const int z = bxi >= n ? 1 : 0;
    const int row0 = bxi - z * n;
    const void * wsel = z ? w1 : w0;
    const OwlQ80Block * w = static_cast<const OwlQ80Block *>(wsel);
    __half * y = out + std::size_t(z) * std::size_t(m) * std::size_t(ld_dst);

    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int blocks_per_row = k / 32;
    const int x_stride = k / 32;
    const int kqs = 2 * (tid % 4);
    float tmp[NCOLS] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int kbx = tid / T; kbx < blocks_per_row; kbx += BPI) {
        const OwlQ80Block * wb = w + std::size_t(row0) * blocks_per_row + kbx;
        const int v0 = owl_mmvq_load_int_b2(wb->qs, kqs);
        const int v1 = owl_mmvq_load_int_b2(wb->qs, kqs + 1);
        const float d0 = __half2float(wb->d);
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) {
            const OwlQ81Block * xb = static_cast<const OwlQ81Block *>(xq)
                + std::size_t(j) * x_stride + kbx;
            const int * u = reinterpret_cast<const int *>(xb->qs);
            int sumi = 0;
            sumi = __dp4a(v0, u[kqs], sumi);
            sumi = __dp4a(v1, u[kqs + 1], sumi);
            const float d1 = __low2float(xb->ds);
            tmp[j] += d0 * d1 * float(sumi);
        }
    }

    __shared__ float partial[3][NCOLS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) {
            partial[threadIdx.y - 1][j][threadIdx.x] = tmp[j];
        }
    }
    __syncthreads();
    if (threadIdx.y > 0) {
        return;
    }
#pragma unroll
    for (int j = 0; j < NCOLS; ++j) {
#pragma unroll
        for (int l = 0; l < 3; ++l) {
            tmp[j] += partial[l][j][threadIdx.x];
        }
        tmp[j] = owl_mmvq_warp_sum(tmp[j]);
        if (threadIdx.x == 0 && j < m) {
            y[std::size_t(j) * std::size_t(ld_dst) + row0] = __float2half(tmp[j]);
        }
    }
}
