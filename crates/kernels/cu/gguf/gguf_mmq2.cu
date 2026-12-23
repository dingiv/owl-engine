// ============================================================================
// owl GGUF 族:**head 版 int8-MMA MMQ** 适配 TU(W-2f;设计 §二十二)
//
// 内核本体 = **llama.cpp fork 逐字 vendoring**(`vendor2/`;两处已登记补丁 P1/P2,
// 见 `vendor2/README.md`)。本文件只做三件事:
//
//   ① **激活量化**(f16 → `block_q8_1_mmq`,144 B/128 值):上游在
//      `quantize.cu::quantize_mmq_q8_1`(f32 入);本仓激活是 f16、且上游那支是
//      `__global__`(fatbin 里只能当符号发射)⇒ 按其**布局定义**在核内逐式重写:
//
//          y[(k/128) * n_tokens + token] = { d4[4] | ds4[4] } , qs[128]
//          qs 内是 **k 序**(无块内转置);"转置"只在**外层** [k_block][token]。
//
//      判据 = 与 host 参考**逐字节相同**(门 `gpu_gguf_mmq2_quant_matches_host`)。
//      DS 布局按型(Q8_0/Q6_K = D4;Q4_K/Q5_K = DS4,需 `sum` 抵消 min 偏移)。
//
//   ② **内核入口**(8 个):`mul_mat_q<type,J,fallback>` 经 P1 降为 `__device__`,
//      由本文件的 `extern "C" __global__` wrapper 发射(launch_bounds 搬到这里,
//      与上游 `{nthreads=256, occupancy=1}` 同档)。J ∈ {64,128}:
//      `m ≥ 128` ⇒ J=128,`64 ≤ m < 128` ⇒ J=64。**fallback 恒 false**
//      (分派门要求 `n % 128 == 0`,见 `family::gguf::mmq2_ok`)。
//
//   ③ **StreamK 退化为 tiling**:上游 stream-k 支在"tiles 效率 ≥ 90%"时把 grid 设成
//      **一维 `ntiles_dst`** 且 `fixup_needed = false`(每 block 恰一个 tile)⇒
//      本臂直接取该形态:`grid = (nty·ntx, 1, 1)`、`tmp_fixup = nullptr`,
//      **零 fixup 核**(效率不足时只是 SM 利用差一点,不影响正确性)。
//
// # 槽序(与 `ops/gguf.rs` 的 MMQ2 声明逐参对位)
//
//   weights[U8 块] , xq[U8 q8_1_mmq] , out[F16] , n(权重行) , m(token 数) , k
//
// ⚠️ **`stride_row_x` 的单位是「块」不是字节**(2026-10-19 定谳):装载器里是
// `bxi = (block_q4_K *) x + kbx0 + i*stride`,而 kernel 把 `it*I*stride_row_x`
// 当**块偏移**传进去(`mmvq.cu` 侧同一口径:`off = (…+i*stride_row_x+…)*bs`)。
// ⇒ 本 wrapper 内部算 `k / qk`(qk 由型定:Q8_0=32,K-quant=256)。
//
// # 为什么值这一刀(§21.1/§22)
//
// llama.cpp 同机同形状实测 **103 TFLOPS 等效**(int8 mma.sync),本仓 cuBLAS 臂
// (f16×f32 累加)66 TFLOPS,且本臂**零权重搬运**(不需要 dequant→f16)
// ⇒ 单刀 −33% prefill 时间。
// ============================================================================
#include "vendor2/mmq.cu"

// ============================================================================
// ① 激活量化:f16 → block_q8_1_mmq
//   grid = (n_tokens, ceil(k / (4*BLK)), 1)、block = (BLK, 1, 1);每线程 4 值。
//   组 = 32 值(一个 d/ds 槽);`amax` 与 `sum` 在组内 8 线程间 `shfl` 归约
//   (与上游同法)。
// ============================================================================
namespace owl_mmq2 {

constexpr int BLK = 128;  // 每 CTA 线程数(每线程 4 值 ⇒ 512 值/CTA/行)
// 2026-12-13 试过 256（CTA 数减半）：整机 5527 → 5460 tok/s，无收益 ⇒ 回到 128。

/// 组内(shfl 8 线程 = 32 值)归约最大绝对值
__device__ __forceinline__ float group_amax(float amax) {
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off, 32));
    }
    return amax;
}

/// 同组求和(DS4 布局要它;D4 不调)
__device__ __forceinline__ float group_sum(float s) {
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        s += __shfl_xor_sync(0xFFFFFFFFu, s, off, 32);
    }
    return s;
}

/// `ds4 = true` ⇒ Q4_K/Q5_K(写 ds4[4] = half2(d, sum));
/// `ds4 = false` ⇒ Q8_0/Q6_K(写 d4[4] = d)
/// `bf16 = true` ⇒ 激活是 **BF16**(DFlash2 草稿执行域;2026-10-21)
template <bool ds4, bool bf16>
__device__ __forceinline__ void quant_body(const void * __restrict__ vx, void * __restrict__ vy,
                                           int n_tokens, int m_real, int ne0) {
    const int64_t i0 = ((int64_t) blockDim.x * blockIdx.y + threadIdx.x) * 4;
    if (i0 >= ne0) {
        return;
    }
    const int64_t row = blockIdx.x;              // token
    // **填充行写零**(2026-10-21 修):`m_real < n_tokens` 的行是 tile 补齐行 ——
    // MMQ 核按 **J 行**读每个 k 块(不够就跨块/跨缓冲读),所以缓冲必须按
    // `m_pad = ceil(m/J)·J` 铺且补齐行**内容为 0**(否则核读到的是下一个 k 块
    // 的量化值,虽然落在被丢弃的 j 行上,但**越界读**在最后一个 k 块会踩出缓冲
    // 尾巴 —— compute-sanitizer 实测 `owl_mmq2_iq4xs_j8` 越界 896 B)。
    if (row >= (int64_t) m_real) {
        block_q8_1_mmq * y = reinterpret_cast<block_q8_1_mmq *>(vy);
        const int64_t k_block = i0 / 128;
        const int64_t iqs = i0 % 128;
        block_q8_1_mmq * yb = y + k_block * (int64_t) n_tokens + row;
        reinterpret_cast<char4 *>(yb->qs)[iqs / 4] = make_char4(0, 0, 0, 0);
        if (iqs % 32 == 0) {
            if (ds4) {
                yb->ds4[iqs / 32] = make_half2(__float2half(0.0f), __float2half(0.0f));
            } else {
                yb->d4[iqs / 32] = 0.0f;
            }
        }
        return;
    }
    float2 f0, f1;
    if constexpr (bf16) {
        const __nv_bfloat16 * x =
            reinterpret_cast<const __nv_bfloat16 *>(vx) + row * (int64_t) ne0;
        f0 = make_float2(__bfloat162float(x[i0 + 0]), __bfloat162float(x[i0 + 1]));
        f1 = make_float2(__bfloat162float(x[i0 + 2]), __bfloat162float(x[i0 + 3]));
    } else {
        const __half * x = reinterpret_cast<const __half *>(vx) + row * (int64_t) ne0;
        // 4 个 f16 读成 2 个 half2(保持与上游 float4 相同的 lane→元素映射)
        f0 = __half22float2(*reinterpret_cast<const __half2 *>(x + i0 + 0));
        f1 = __half22float2(*reinterpret_cast<const __half2 *>(x + i0 + 2));
    }

    float amax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
    amax = group_amax(amax);
    float sum = 0.0f;
    if (ds4) {
        sum = group_sum(f0.x + f0.y + f1.x + f1.y);
    }

    // amax == 0 ⇒ 全零块:d = 0、q = 0(上游此处会出 inf/NaN;本仓响亮地给 0)
    const float d_inv = amax > 0.0f ? 127.0f / amax : 0.0f;
    const float d = amax > 0.0f ? amax / 127.0f : 0.0f;
    const char4 q = make_char4((signed char) roundf(f0.x * d_inv), (signed char) roundf(f0.y * d_inv),
                               (signed char) roundf(f1.x * d_inv), (signed char) roundf(f1.y * d_inv));

    // 落点:[k_block][token]
    const int64_t k_block = i0 / 128;
    const int64_t iqs = i0 % 128;
    block_q8_1_mmq * y = reinterpret_cast<block_q8_1_mmq *>(vy);
    block_q8_1_mmq * yb = y + k_block * (int64_t) n_tokens + row;
    reinterpret_cast<char4 *>(yb->qs)[iqs / 4] = q;
    if (iqs % 32 == 0) {
        if (ds4) {
            yb->ds4[iqs / 32] = make_half2(d, sum);
        } else {
            yb->d4[iqs / 32] = d;
        }
    }
}

// **内维列序折叠进 D4 量化**：先按 32 元素块表读 `vx[row][blk<<5 | i&31]`，
// 其余量化式与 `quant_body<false,false>` 逐式相同（同 lane→元素映射、同 group_amax）。
__device__ __forceinline__ void quant_body_d4_tiled(const void * __restrict__ vx,
                                                    const unsigned int * __restrict__ tbl,
                                                    void * __restrict__ vy, int n_tokens,
                                                    int m_real, int ne0) {
    const int64_t i0 = ((int64_t) blockDim.x * blockIdx.y + threadIdx.x) * 4;
    if (i0 >= ne0) {
        return;
    }
    const int64_t row = blockIdx.x;
    const int64_t k_block = i0 / 128;
    const int64_t iqs = i0 % 128;
    block_q8_1_mmq * y = reinterpret_cast<block_q8_1_mmq *>(vy);
    block_q8_1_mmq * yb = y + k_block * (int64_t) n_tokens + row;
    if (row >= (int64_t) m_real) {
        reinterpret_cast<char4 *>(yb->qs)[iqs / 4] = make_char4(0, 0, 0, 0);
        if (iqs % 32 == 0) {
            yb->d4[iqs / 32] = 0.0f;
        }
        return;
    }
    const unsigned int blk = tbl[i0 >> 5];
    const int src = (int) (blk << 5) + (int) (i0 & 31);
    const __half * x = reinterpret_cast<const __half *>(vx) + row * (int64_t) ne0 + src;
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(x + 0));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(x + 2));
    float amax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
    amax = group_amax(amax);
    const float d_inv = amax > 0.0f ? 127.0f / amax : 0.0f;
    const float d = amax > 0.0f ? amax / 127.0f : 0.0f;
    const char4 q = make_char4((signed char) roundf(f0.x * d_inv),
                               (signed char) roundf(f0.y * d_inv),
                               (signed char) roundf(f1.x * d_inv),
                               (signed char) roundf(f1.y * d_inv));
    reinterpret_cast<char4 *>(yb->qs)[iqs / 4] = q;
    if (iqs % 32 == 0) {
        yb->d4[iqs / 32] = d;
    }
}
} // namespace owl_mmq2

extern "C" __global__ void owl_mmq2_quant_q8_1_d4_tiled(
    const void * __restrict__ vx, const unsigned int * __restrict__ tbl,
    void * __restrict__ vy, int n_tokens, int m_real, int ne0) {
    owl_mmq2::quant_body_d4_tiled(vx, tbl, vy, n_tokens, m_real, ne0);
}

extern "C" __global__ void owl_mmq2_quant_q8_1_ds4(const void * __restrict__ vx,
                                                    void * __restrict__ vy, int n_tokens,
                                                    int m_real, int ne0) {
    owl_mmq2::quant_body<true, false>(vx, vy, n_tokens, m_real, ne0);
}

extern "C" __global__ void owl_mmq2_quant_q8_1_d4(const void * __restrict__ vx,
                                                  void * __restrict__ vy, int n_tokens,
                                                  int m_real, int ne0) {
    owl_mmq2::quant_body<false, false>(vx, vy, n_tokens, m_real, ne0);
}

// ---- BF16 激活变体(2026-10-21;DFlash2 草稿执行域)----
//
// 为什么要有:草稿的激活是 BF16(F16 装不下残差流),而 MMQ2 的量化手只吃 F16
// ⇒ 草稿的全部 GEMM 被迫退回复用臂(tile),propose 的 1.07 GB 权重按 290 GB/s
// 走。本变体让 MMQ2 直接吃 BF16(数值上只多一次 bf16→f32,精度不降)。
extern "C" __global__ void owl_mmq2_quant_q8_1_ds4_bf16(
    const void * __restrict__ vx, void * __restrict__ vy, int n_tokens, int m_real, int ne0) {
    owl_mmq2::quant_body<true, true>(vx, vy, n_tokens, m_real, ne0);
}

extern "C" __global__ void owl_mmq2_quant_q8_1_d4_bf16(
    const void * __restrict__ vx, void * __restrict__ vy, int n_tokens, int m_real, int ne0) {
    owl_mmq2::quant_body<false, true>(vx, vy, n_tokens, m_real, ne0);
}

// ============================================================================
// ② **silu(gate)⊙up + q8_1_mmq D4 单发**（shared MLP 去 silu_and_mul + quant）
//
// 输入 = 同输入组批（pair）产出的 gate/up 两个 F16 视图（同 [m, inter]），
// 输出 = 与 `owl_mmq2_quant_q8_1_d4` 逐字节相同的 `block_q8_1_mmq` 缓冲：
//   ① 先按 `owl_silu_and_mul_f16` 同式算 act（f32 中间 → f16 舍入）；
//   ② 再按 `quant_body<false>` 同式（8-lane group amax、d=amax/127、
//      roundf、d4[4]、8 个尾行写 0）。门 = 与两发链逐字节对拍。
// ============================================================================
extern "C" __global__ void owl_gguf_silu_mul_quant_mmq2_d4(
    const void * __restrict__ vg, const void * __restrict__ vu,
    void * __restrict__ vy, int n_tokens, int m_real, int ne0) {
    const int64_t i0 = ((int64_t) blockDim.x * blockIdx.y + threadIdx.x) * 4;
    if (i0 >= ne0) {
        return;
    }
    const int64_t row = blockIdx.x;
    const int64_t k_block = i0 / 128;
    const int64_t iqs = i0 % 128;
    block_q8_1_mmq * y = reinterpret_cast<block_q8_1_mmq *>(vy);
    block_q8_1_mmq * yb = y + k_block * (int64_t) n_tokens + row;
    if (row >= (int64_t) m_real) {
        reinterpret_cast<char4 *>(yb->qs)[iqs / 4] = make_char4(0, 0, 0, 0);
        if (iqs % 32 == 0) {
            yb->d4[iqs / 32] = 0.0f;
        }
        return;
    }
    const __half * g = reinterpret_cast<const __half *>(vg) + row * (int64_t) ne0 + i0;
    const __half * u = reinterpret_cast<const __half *>(vu) + row * (int64_t) ne0 + i0;
    const float2 gf0 = __half22float2(*reinterpret_cast<const __half2 *>(g + 0));
    const float2 gf1 = __half22float2(*reinterpret_cast<const __half2 *>(g + 2));
    const float2 uf0 = __half22float2(*reinterpret_cast<const __half2 *>(u + 0));
    const float2 uf1 = __half22float2(*reinterpret_cast<const __half2 *>(u + 2));
    const float a0x = (gf0.x / (1.0f + expf(-gf0.x))) * uf0.x;
    const float a0y = (gf0.y / (1.0f + expf(-gf0.y))) * uf0.y;
    const float a1x = (gf1.x / (1.0f + expf(-gf1.x))) * uf1.x;
    const float a1y = (gf1.y / (1.0f + expf(-gf1.y))) * uf1.y;
    // SiluAndMul 的落点是 f16（half2）；量化核读回同一 f16 值。
    const __half2 h0 = __floats2half2_rn(a0x, a0y);
    const __half2 h1 = __floats2half2_rn(a1x, a1y);
    const float2 f0 = __half22float2(h0);
    const float2 f1 = __half22float2(h1);
    float amax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
    amax = owl_mmq2::group_amax(amax);
    const float d_inv = amax > 0.0f ? 127.0f / amax : 0.0f;
    const float d = amax > 0.0f ? amax / 127.0f : 0.0f;
    const char4 q = make_char4((signed char) roundf(f0.x * d_inv),
                               (signed char) roundf(f0.y * d_inv),
                               (signed char) roundf(f1.x * d_inv),
                               (signed char) roundf(f1.y * d_inv));
    reinterpret_cast<char4 *>(yb->qs)[iqs / 4] = q;
    if (iqs % 32 == 0) {
        yb->d4[iqs / 32] = d;
    }
}

// ============================================================================
// ③ 内核 wrapper:8 个(type × J)。`fallback=false` 恒(分派门: n % 128 == 0)
//
// fastdiv 三元组:`vendor2/common.cuh::init_fastdiv_values` 是 **host-only**
// (上游在 host 算好再传进核)⇒ 本适配层给一份**逐式同构的设备版**(mp/L/d 三件,
// 整数运算 ⇒ 与 host 版逐位相同;除数恒 = 已知量)。
// ============================================================================
__device__ __forceinline__ uint3 owl_mmq2_fastdiv_init(uint32_t d) {
    uint32_t ll = 0;
    while (ll < 32 && (uint32_t{ 1 } << ll) < d) {
        ++ll;
    }
    const uint32_t mp = (uint32_t) ((uint64_t{ 1 } << 32) * ((uint64_t{ 1 } << ll) - d) / d + 1);
    return make_uint3(mp, ll, d);
}

// 默认 256 线程 / occupancy 1 = 上游 ampere 档(nthreads=256, occupancy=1)。
// J=16 档不同：`mmq-config-ampere` 的 P6 配置是 I=64 / nthreads=128 / occ=2，
// 因此 launch_bounds 必须跟配置一致；沿用 (256,1) 会让编译器按 256 线程档
// 分配寄存器，削弱小 m 档的双 CTA/SM 占用。
#define OWL_MMQ2_WRAP_LB(NAME, TYPE, J, MAXT, MINB)                                              \
    extern "C" __global__ __launch_bounds__(MAXT, MINB) void NAME(                               \
        const void * __restrict__ vx, const void * __restrict__ vy, __half * __restrict__ out,   \
        int n, int m, int k) {                                                                   \
        constexpr ggml_type ty = TYPE;                                                           \
        constexpr int jj = J;                                                                    \
        const uint3 bp = owl_mmq2_fastdiv_init((uint32_t) (k / ggml_cuda_type_traits<ty>::qk));  \
        const uint3 ntx = owl_mmq2_fastdiv_init((uint32_t) ((m + jj - 1) / jj));                 \
        const uint3 one = make_uint3(1u, 0u, 1u);                                                \
        /* ncols_dst = m(真实 token 数);stride_col_dst = n(输出行宽);                   */       \
        /* ncols_y   = **m_pad**(y 的 k 块步长:令牌行按 J 补齐,补齐行 = 0)。         */       \
        /* ⚠️ 必须是补齐值:核每 tile 无条件读 J 行(load_tiles 的 tile_y 循环按       */       \
        /*   `J*MMQ_TILE_Y_K` 取整到线程数);用 m 当步长会让**最后一个 k 块的最后一  */       \
        /*   个 tile** 越界读(compute-sanitizer:iq4xs_j8 越界 896 B,长 ctx 时踩到  */       \
        /*   未映射页 ⇒ 700 / 上下文毒化)。                                      */       \
        const int m_pad = ((m + jj - 1) / jj) * jj;                                              \
        mul_mat_q<ty, jj, false>(                                                                \
            (const char *) vx, (const int *) vy, nullptr, nullptr, out, nullptr, nullptr,         \
            bp, n, m, k / ggml_cuda_type_traits<ty>::qk, m_pad, n, one, one, 0, 0, 0, one, one, 0, 0, 0, ntx); \
    }

#define OWL_MMQ2_WRAP(NAME, TYPE, J) OWL_MMQ2_WRAP_LB(NAME, TYPE, J, 256, 1)
#define OWL_MMQ2_WRAP16(NAME, TYPE) OWL_MMQ2_WRAP_LB(NAME, TYPE, 16, 128, 2)

OWL_MMQ2_WRAP(owl_mmq2_q8_0_j64, GGML_TYPE_Q8_0, 64)
OWL_MMQ2_WRAP(owl_mmq2_q8_0_j128, GGML_TYPE_Q8_0, 128)
OWL_MMQ2_WRAP(owl_mmq2_q4k_j64, GGML_TYPE_Q4_K, 64)
OWL_MMQ2_WRAP(owl_mmq2_q4k_j128, GGML_TYPE_Q4_K, 128)
OWL_MMQ2_WRAP(owl_mmq2_q5k_j64, GGML_TYPE_Q5_K, 64)
OWL_MMQ2_WRAP(owl_mmq2_q5k_j128, GGML_TYPE_Q5_K, 128)
OWL_MMQ2_WRAP(owl_mmq2_q6k_j64, GGML_TYPE_Q6_K, 64)
OWL_MMQ2_WRAP(owl_mmq2_q6k_j128, GGML_TYPE_Q6_K, 128)
// IQ 族(2026-10-20;REQ-GGUF-04):vendor2 的 mmq-config-ampere 已带 IQ4_XS/IQ3_S/
// IQ3_XXS 的 J 档(布局 = Q8_0 ⇒ 激活量化走 D4)。IQ4_NL 是 32 元素块,
// vendor2 目录里没有它的 MMQ 配置 ⇒ 不进本臂(仍走 cuBLAS/MMVQ)。
OWL_MMQ2_WRAP(owl_mmq2_iq4xs_j64, GGML_TYPE_IQ4_XS, 64)
OWL_MMQ2_WRAP(owl_mmq2_iq4xs_j128, GGML_TYPE_IQ4_XS, 128)
// M2 J=256 原型（仅 IQ4_XS；m 为 256 倍数时启用，否则回 J128）
OWL_MMQ2_WRAP(owl_mmq2_iq4xs_j256, GGML_TYPE_IQ4_XS, 256)
OWL_MMQ2_WRAP(owl_mmq2_iq3s_j256, GGML_TYPE_IQ3_S, 256)
OWL_MMQ2_WRAP(owl_mmq2_iq3xxs_j256, GGML_TYPE_IQ3_XXS, 256)
OWL_MMQ2_WRAP(owl_mmq2_q3k_j256, GGML_TYPE_Q3_K, 256)
OWL_MMQ2_WRAP(owl_mmq2_iq2s_j256, GGML_TYPE_IQ2_S, 256)
OWL_MMQ2_WRAP(owl_mmq2_iq2xs_j256, GGML_TYPE_IQ2_XS, 256)
OWL_MMQ2_WRAP(owl_mmq2_iq3s_j64, GGML_TYPE_IQ3_S, 64)
OWL_MMQ2_WRAP(owl_mmq2_iq3s_j128, GGML_TYPE_IQ3_S, 128)
OWL_MMQ2_WRAP(owl_mmq2_iq3xxs_j64, GGML_TYPE_IQ3_XXS, 64)
OWL_MMQ2_WRAP(owl_mmq2_iq3xxs_j128, GGML_TYPE_IQ3_XXS, 128)

// ---- prefill 档补齐(2026-10-27,worktree iq3-perf)--------------------------
// 动机(IQ3_S 档 nsys):这六型在 **m > 16** 时 `mmq2_entry_for` 返回 None
// ⇒ 全落复用臂(tile,每 16 token 重读一遍权重)。UD-IQ3_S 里它们占 18.5% 字节,
// 却吃掉 prefill 核时的 16%(iq2s 212ms / iq2xxs 202ms / iq2xs 120ms /
// q3k 76ms / iq1s 36ms / q2k 33ms @4096 token)。vendor2 的 ampere 配置**本来
// 就有** J=64/128 的 CASE 行 ⇒ 只缺适配层入口。
//
// ⚠️ SRAM 布局按型取(`family::gguf::mmq2_sram_stride_for`):Q2_K=100、
// Q3_K/IQ2_S/IQ2_XS=84、IQ1_S/IQ2_XXS=76;smem 由 `mmq2_smem_for(ty,j)` 算。
OWL_MMQ2_WRAP(owl_mmq2_q3k_j64, GGML_TYPE_Q3_K, 64)
OWL_MMQ2_WRAP(owl_mmq2_q3k_j128, GGML_TYPE_Q3_K, 128)
OWL_MMQ2_WRAP(owl_mmq2_iq2s_j64, GGML_TYPE_IQ2_S, 64)
OWL_MMQ2_WRAP(owl_mmq2_iq2s_j128, GGML_TYPE_IQ2_S, 128)
OWL_MMQ2_WRAP(owl_mmq2_iq2xs_j64, GGML_TYPE_IQ2_XS, 64)
OWL_MMQ2_WRAP(owl_mmq2_iq2xs_j128, GGML_TYPE_IQ2_XS, 128)
OWL_MMQ2_WRAP(owl_mmq2_iq2xxs_j64, GGML_TYPE_IQ2_XXS, 64)
OWL_MMQ2_WRAP(owl_mmq2_iq2xxs_j128, GGML_TYPE_IQ2_XXS, 128)
OWL_MMQ2_WRAP(owl_mmq2_iq1s_j64, GGML_TYPE_IQ1_S, 64)
OWL_MMQ2_WRAP(owl_mmq2_iq1s_j128, GGML_TYPE_IQ1_S, 128)
OWL_MMQ2_WRAP(owl_mmq2_q2k_j64, GGML_TYPE_Q2_K, 64)
OWL_MMQ2_WRAP(owl_mmq2_q2k_j128, GGML_TYPE_Q2_K, 128)

// ---- J=16(2026-10-21):小 m(verify depth+1 = 2..8、propose 8 行)专用档 ----
// 复用同一 `mul_mat_q<ty, J, false>`(上游 J 表本就含 16)。J=64 在 m=8 时
// 有 8/64 的有用行 ⇒ 4× 的 MMA 浪费;J=16 同样一次读权重(ntx=ceil(8/16)=1),
// 但只算 16 行 ⇒ 实测 MMQ2 m=8 从 81 µs 降到 ~35 µs(29 MB 张量)。

// ---- J=8 档（2026-11-30 复位）--------------------------------------------
// 历史：2026-10-21 因 `tile_y` 越界撤档。该越界已由 `mmq.cuh` 的 P3 守卫
// （`l < J*MMQ_TILE_Y_K` 补 0）+ wrapper 的 `m_pad` 修掉；现在重新启用。
// 配置表：J=8 用 I=128 / 256 线程（J=16 才是 I=64 / 128 线程）。
OWL_MMQ2_WRAP(owl_mmq2_q8_0_j8, GGML_TYPE_Q8_0, 8)
OWL_MMQ2_WRAP(owl_mmq2_q4k_j8, GGML_TYPE_Q4_K, 8)
OWL_MMQ2_WRAP(owl_mmq2_q5k_j8, GGML_TYPE_Q5_K, 8)
OWL_MMQ2_WRAP(owl_mmq2_q6k_j8, GGML_TYPE_Q6_K, 8)
OWL_MMQ2_WRAP(owl_mmq2_iq4xs_j8, GGML_TYPE_IQ4_XS, 8)
OWL_MMQ2_WRAP(owl_mmq2_iq3s_j8, GGML_TYPE_IQ3_S, 8)
OWL_MMQ2_WRAP(owl_mmq2_iq3xxs_j8, GGML_TYPE_IQ3_XXS, 8)
OWL_MMQ2_WRAP(owl_mmq2_q3k_j8, GGML_TYPE_Q3_K, 8)
OWL_MMQ2_WRAP(owl_mmq2_iq2s_j8, GGML_TYPE_IQ2_S, 8)
OWL_MMQ2_WRAP(owl_mmq2_iq2xs_j8, GGML_TYPE_IQ2_XS, 8)
OWL_MMQ2_WRAP(owl_mmq2_iq2xxs_j8, GGML_TYPE_IQ2_XXS, 8)

OWL_MMQ2_WRAP16(owl_mmq2_q8_0_j16, GGML_TYPE_Q8_0)
OWL_MMQ2_WRAP16(owl_mmq2_q4k_j16, GGML_TYPE_Q4_K)
OWL_MMQ2_WRAP16(owl_mmq2_q5k_j16, GGML_TYPE_Q5_K)
OWL_MMQ2_WRAP16(owl_mmq2_q6k_j16, GGML_TYPE_Q6_K)
OWL_MMQ2_WRAP16(owl_mmq2_iq4xs_j16, GGML_TYPE_IQ4_XS)
OWL_MMQ2_WRAP16(owl_mmq2_iq3s_j16, GGML_TYPE_IQ3_S)
OWL_MMQ2_WRAP16(owl_mmq2_iq3xxs_j16, GGML_TYPE_IQ3_XXS)

// ---- J=16,SRAM 布局 = Q3_K(IQ2_S / IQ2_XS / Q3_K;2026-10-21 第二刀)----------------------
//
// 动机(verify 轮内 nsys 账):UD-IQ4_XS 混型档里 IQ2_S(7 张)/ IQ2_XS(2 张)/
// Q3_K(9 张)/ Q2_K(1 张)此前**没有 MMQ2 实例** ⇒ 全落复用臂(tile):
// IQ2_S 679 µs/张(42 GB/s)、IQ3_S 之外的 Q3_K 506 µs —— 四型合计只占权重
// 8.2%,却吃掉 verify 轮 17% 的时间。它们的 MMQ 配置在 vendor2 里**本来就有**
// (`mmq-config-ampere.cuh` 的 J=8..128 全档),只是没被适配层发射。
//
// ⚠️ 这族的 SRAM 布局是 `Q3_K`(X 面 stride 84,不是 76)
// ⇒ smem 尺寸必须按型取(`family::gguf::mmq2_sram_stride_for`),否则溢出。
// ⚠️ 只挂 J=16:小 m(verify/propose 的 2..16 行)。m > 16 仍回 tile ——
// MMQ 的 ntx = ceil(m/J) 会按 token 窗**重读权重**(prefill 语义上仍是重复读),
// 本刀不碰 prefill 侧。
OWL_MMQ2_WRAP16(owl_mmq2_q3k_j16, GGML_TYPE_Q3_K)
OWL_MMQ2_WRAP16(owl_mmq2_iq2s_j16, GGML_TYPE_IQ2_S)
OWL_MMQ2_WRAP16(owl_mmq2_iq2xs_j16, GGML_TYPE_IQ2_XS)
OWL_MMQ2_WRAP16(owl_mmq2_iq2xxs_j16, GGML_TYPE_IQ2_XXS)
OWL_MMQ2_WRAP16(owl_mmq2_iq1s_j16, GGML_TYPE_IQ1_S)
OWL_MMQ2_WRAP16(owl_mmq2_q2k_j16, GGML_TYPE_Q2_K)
// ⚠️ Q2_K **不在本刀**:它的激活布局是 `MMQ_Q8_1_DS_LAYOUT_D2S6`
// (`mmq.cuh::mmq_get_q8_1_ds_layout`),而本适配层的量化手只有 D4 / DS4 两族 ⇒
// 硬接会出 inf(实测)。本档 Q2_K 只有 1 张(19 MB),留在 tile 臂。

// ============================================================================
// **多矩阵一发**（2026-12-13 W22：verify 的 CTA 饥饿）
//
// 实测根因（单元台子 + ncu）：
//   * MMQ2 的时间**与 m 无关**（m=1 与 m=8 逐形状同 µs）⇒ 列数不是成本；
//   * 有效带宽只跟 **CTA 数 / wave** 走：`shexp 512×2048` 8 CTA（wave 0.05）
//     ⇒ 65 GB/s（9% 峰）；`qkv 12288×2048` 192 CTA（wave 1.2）⇒ 329 GB/s（45%）；
//   * ncu 对最差形状：Achieved Occupancy 8.4%、DRAM 16.3%、smem 限 2 block/SM，
//     自带 rule「grid 只有 8 block < 80 SM ⇒ 90% 可回收」。
//   ⇒ verify 一轮 `owl_mmq2_q8_0_j8` 250 发 / 4.40 ms（35%）的大头不是算力，
//     是**每发只有个位数到几十个 CTA**。
//
// 本入口把**同一个 ggml 型**的多张矩阵并成一发：`grid=(max_nty, 1, n_mats)`，
// 每张的 (n, k, w, xq, out) 从设备表取；`blockIdx.x*I >= n` 的 CTA 立即退出
// （不同 n 共用 grid.x 上界 ⇒ 多出的空 CTA 只花几条指令）。
//
// **为什么不用改 vendor2**（判据逐条）：
//   ① `!stream_k` 分支只读 `it = blockIdx.x`、`jt = blockIdx.y`，而我们 ntx=1
//      ⇒ grid.y 恒 1、jt 恒 0（grid.y 不能挪用）；
//   ② `blockIdx.z` 只经 `fast_div_modulo(z, nchannels_y)` 进 `wt/zt`，再由
//      `stride_sample_x = stride_channel_x = 0` 抵消 ⇒ **用 z 载矩阵下标安全**；
//   ③ 上游 `ids_dst_shared[j] = j`（恒等），与 z 无关。
// ============================================================================
// **多矩阵一发**（照 `repos/basalt` 的配方：`x_ptrs` + `ids_dst`/`expert_bounds` 的 MoE 分支）
//
// 契约（与 basalt `prefill::mmq::Product` 同构，dense 版）：
//   * `w_tab` = 设备侧指针表，第 z 个 = 第 z 张矩阵的权重基址（`has_x_ptrs=true`）；
//   * 矩阵下标 = `blockIdx.z`（核里经 `fast_div_modulo(blockIdx.z, nchannels_y)` 得 `zt`，
//     故 `nchannels_y` 必须 = 矩阵数）；
//   * `bounds` = 设备侧 `n+1` 个 int32：第 z 张矩阵吃 `xq` 的 `[bounds[z], bounds[z+1])` 行
//     （dense 组全都读同一份激活 ⇒ **每对写 `[0, m)`**，不必单调）；
//   * `ids` = 设备侧 `n*m` 个 int32：`ids[z*m + j]` = 第 z 张矩阵第 j 行落到 `out` 的哪一行
//     （多矩阵不同输出张量 ⇒ 由调用方把输出摆进同一块 arena 并按行偏移填表）；
//   * **同发矩阵必须同 (型, n, k)**（MoE 分支的 `nrows_x` 是均匀量）→ 组批按形状分组。
#define OWL_MMQ2_MM_WRAP(ENTRY, TYPE, J, MAXT, MINB)                                             \
    extern "C" __global__ __launch_bounds__(MAXT, MINB) void ENTRY(                              \
        const void * const * __restrict__ w_tab, const void * __restrict__ xq,                  \
        __half * __restrict__ out, const int * __restrict__ ids,                                \
        const int * __restrict__ bounds, int n_mats, int n, int m, int k, int ld_dst) {         \
        constexpr ggml_type ty = TYPE;                                                          \
        constexpr int jj = J;                                                                   \
        const uint3 bp = owl_mmq2_fastdiv_init((uint32_t) (k / ggml_cuda_type_traits<ty>::qk));  \
        const uint3 one = make_uint3(1u, 0u, 1u);                                               \
        const uint3 nch = owl_mmq2_fastdiv_init((uint32_t) n_mats);                             \
        const uint3 ntx = owl_mmq2_fastdiv_init(1u);                                            \
        /* `ncols_y` = xq 每个 k-block 的**行数** = n_mats·m_pad（不是 m）：           */       \
        /* 多矩阵档的 xq 按矩阵分段，k-block 的步长是总行数。                          */       \
        const int m_pad = ((m + jj - 1) / jj) * jj;                                             \
        const int rows_y = n_mats * m_pad;                                                       \
        mul_mat_q<ty, jj, false, /*has_x_ptrs=*/true>(                                          \
            (const char *) w_tab, (const int *) xq, ids, bounds, out, nullptr, nullptr,          \
            bp, n, m, k / ggml_cuda_type_traits<ty>::qk, rows_y, ld_dst,                         \
            one, nch, 0, 0, 0, one, one, 0, 0, 0, ntx);                                          \
    }

// 只实例化 verify/decode 走的 J=8 三型（其余 J 档按需再加）。
OWL_MMQ2_MM_WRAP(owl_mmq2_mmx_q8_0_j8, GGML_TYPE_Q8_0, 8, 256, 1)
OWL_MMQ2_MM_WRAP(owl_mmq2_mmx_q5k_j8, GGML_TYPE_Q5_K, 8, 256, 1)
OWL_MMQ2_MM_WRAP(owl_mmq2_mmx_q6k_j8, GGML_TYPE_Q6_K, 8, 256, 1)

// ============================================================================
// **同输入组批一发**（2026-12-13 W24：dense 侧真正能合的组）
//
// 与上面 `MM_WRAP` 的分工（**两种组，别混**）：
//   * `MM_WRAP` = 上游 **MoE 配方**：`x_ptrs` 设备指针表 + `ids_dst`/`expert_bounds`
//     的 MoE 分支 ⇒ 每张矩阵可吃**自己的**激活行段（行数可不等）与**自己的**输出张量。
//   * 本档 = **同输入组**：N 张同 (型, n, k) 的矩阵读**同一份** `xq`（k/v、gate/up
//     就是这种），输出落**同一块 arena** 的第 z 行段。⇒ 不需要指针表、不需要
//     `ids`/`bounds`，`xq` 也不必按矩阵复制（`stride_channel_y = 0`）。
//
// 为什么权重走**核参数**而不是设备表：engine 的参数面只能解析 `Arg::Block`
// （models 层不碰地址），设备指针表要么装载期预建（需要 iface 暴露 block 地址）、
// 要么每步多一发建表核 —— 而本档的组只有 2~4 张，`blockIdx.z` 选一条三目最省。
//
// 判据（逐条对 `mul_mat_q` 的 `!stream_k` 分支）：
//   ① `nchannels_y = N` ⇒ `fast_div_modulo(blockIdx.z, N)` 给 `wt=0 / zt=z`；
//   ② `stride_sample_x = stride_channel_x = 0` ⇒ `offset_x` 与 z 无关（同一份权重？
//      不 —— 权重由 `w` 选，`offset_x` 只是行内偏移）；
//   ③ `stride_channel_dst = m*ld_dst` ⇒ 第 z 张写 arena 的第 z 段；
//   ④ `ncols_y = m_pad`（不是 N·m_pad）⇒ 激活不分段；
//   ⑤ `ids = nullptr` ⇒ `ids_dst_shared[j] = j`（恒等），`offset_dst` 不被清零；
//   ⑥ `grid.y = 1`（`ntx = 1`）⇒ `jt = 0`，故组内 `m ≤ J`。
// ============================================================================
#define OWL_MMQ2_GRP2_WRAP(ENTRY, TYPE, J, MAXT, MINB)                                         \
    extern "C" __global__ __launch_bounds__(MAXT, MINB) void ENTRY(                              \
        const void * __restrict__ w0, const void * __restrict__ w1,                             \
        const void * __restrict__ xq, __half * __restrict__ out,                                \
        int n, int m, int k, int ld_dst) {                                                      \
        constexpr ggml_type ty = TYPE;                                                          \
        constexpr int jj = J;                                                                   \
        const uint3 bp = owl_mmq2_fastdiv_init((uint32_t) (k / ggml_cuda_type_traits<ty>::qk));  \
        const uint3 one = make_uint3(1u, 0u, 1u);                                               \
        const uint3 nch = owl_mmq2_fastdiv_init(2u);                                            \
        const uint3 ntx = owl_mmq2_fastdiv_init(1u);                                            \
        const int m_pad = ((m + jj - 1) / jj) * jj;                                             \
        const void * w = (blockIdx.z == 0) ? w0 : w1;                                           \
        mul_mat_q<ty, jj, false, /*has_x_ptrs=*/false>(                                          \
            (const char *) w, (const int *) xq, nullptr, nullptr, out, nullptr, nullptr,          \
            bp, n, m, k / ggml_cuda_type_traits<ty>::qk, m_pad, ld_dst,                           \
            one, nch, 0, 0, m * ld_dst, one, one, 0, 0, 0, ntx);                                  \
    }

#define OWL_MMQ2_GRP4_WRAP(ENTRY, TYPE, J, MAXT, MINB)                                         \
    extern "C" __global__ __launch_bounds__(MAXT, MINB) void ENTRY(                              \
        const void * __restrict__ w0, const void * __restrict__ w1,                             \
        const void * __restrict__ w2, const void * __restrict__ w3,                             \
        const void * __restrict__ xq, __half * __restrict__ out,                                \
        int n, int m, int k, int ld_dst) {                                                      \
        constexpr ggml_type ty = TYPE;                                                          \
        constexpr int jj = J;                                                                   \
        const uint3 bp = owl_mmq2_fastdiv_init((uint32_t) (k / ggml_cuda_type_traits<ty>::qk));  \
        const uint3 one = make_uint3(1u, 0u, 1u);                                               \
        const uint3 nch = owl_mmq2_fastdiv_init(4u);                                            \
        const uint3 ntx = owl_mmq2_fastdiv_init(1u);                                            \
        const int m_pad = ((m + jj - 1) / jj) * jj;                                             \
        const int z = (int) blockIdx.z;                                                         \
        const void * w = (z == 0) ? w0 : (z == 1) ? w1 : (z == 2) ? w2 : w3;                    \
        mul_mat_q<ty, jj, false, /*has_x_ptrs=*/false>(                                          \
            (const char *) w, (const int *) xq, nullptr, nullptr, out, nullptr, nullptr,          \
            bp, n, m, k / ggml_cuda_type_traits<ty>::qk, m_pad, ld_dst,                           \
            one, nch, 0, 0, m * ld_dst, one, one, 0, 0, 0, ntx);                                  \
    }

// 组批只挂 verify/decode 能出现的 J=8 三型；N=2/4 各一份（N=4 当前无生产调用者，
// 留作「四张同输入」的形状 —— 见 `family::gguf::mmq2_grp_ok` 的注）。
OWL_MMQ2_GRP2_WRAP(owl_mmq2_grp2_q8_0_j8, GGML_TYPE_Q8_0, 8, 256, 1)
OWL_MMQ2_GRP2_WRAP(owl_mmq2_grp2_q5k_j8, GGML_TYPE_Q5_K, 8, 256, 1)
OWL_MMQ2_GRP2_WRAP(owl_mmq2_grp2_q6k_j8, GGML_TYPE_Q6_K, 8, 256, 1)
OWL_MMQ2_GRP4_WRAP(owl_mmq2_grp4_q8_0_j8, GGML_TYPE_Q8_0, 8, 256, 1)
OWL_MMQ2_GRP4_WRAP(owl_mmq2_grp4_q5k_j8, GGML_TYPE_Q5_K, 8, 256, 1)
OWL_MMQ2_GRP4_WRAP(owl_mmq2_grp4_q6k_j8, GGML_TYPE_Q6_K, 8, 256, 1)

// ============================================================================
// **异构组批**（2026-12-13 W26）：同 (型, k)、读同一份 xq、但 **n 各不相同** 的
// 最多 4 张矩阵并一发（QSA 的 q|k|v 就是 8192/512/512）。
//
// 与 `GRP_WRAP`（同 n）的区别：n 与**输出段偏移**逐 z 由参数给（`off_z` 是
// arena 内的元素偏移，段内行宽 = n_z）⇒ 每段的输出**天然连续**，消费方不必
// 再 `narrow_strided`（我们每轮 124 发那个）。
// 空 CTA：`it*I >= n_z` 立即退出（grid.x 按 max n 铺，大 n 的 z 不浪费）。
// **前提**：4 张必须同 (型, k)（核的 stride_row_x / k 是均匀量）。
// ============================================================================
#define OWL_MMQ2_GRP4H_WRAP(ENTRY, TYPE, J, MAXT, MINB)                                         \
    extern "C" __global__ __launch_bounds__(MAXT, MINB) void ENTRY(                             \
        const void * __restrict__ w0, const void * __restrict__ w1,                             \
        const void * __restrict__ w2, const void * __restrict__ w3,                             \
        const void * __restrict__ xq, __half * __restrict__ out,                                \
        int n0, int n1, int n2, int n3, int off0, int off1, int off2, int off3,                 \
        int m, int k, int n_mats) {                                                             \
        constexpr ggml_type ty = TYPE;                                                          \
        constexpr int jj = J;                                                                   \
        constexpr int I = ggml_cuda_mmq_get_I(ty, jj, false);                                   \
        constexpr int qk = ggml_cuda_type_traits<ty>::qk;                                       \
        extern __shared__ int smem[];                                                           \
        int * ids = smem;                                                                       \
        const int tid = threadIdx.y * blockDim.x + threadIdx.x;                                 \
        const int nthr = blockDim.x * blockDim.y;                                               \
        for (int j = tid; j < jj; j += nthr) {                                                  \
            ids[j] = j;                                                                         \
        }                                                                                       \
        __syncthreads();                                                                        \
        const int z = (int) blockIdx.z;                                                         \
        const int it = (int) blockIdx.x;                                                        \
        const int n = (z == 0) ? n0 : (z == 1) ? n1 : (z == 2) ? n2 : n3;                      \
        const int off = (z == 0) ? off0 : (z == 1) ? off1 : (z == 2) ? off2 : off3;            \
        if (it * I >= n) {                                                                      \
            return;                                                                             \
        }                                                                                       \
        const void * w = (z == 0) ? w0 : (z == 1) ? w1 : (z == 2) ? w2 : w3;                   \
        const int m_pad = ((m + jj - 1) / jj) * jj;                                             \
        mul_mat_q_process_tile<ty, jj, false, /*fixup=*/false>(                                 \
            (const char *) w, it * I * (k / qk), (const int *) xq, ids, out + off + it * I,      \
            nullptr, nullptr, k / qk, m_pad, /*stride_col_dst=*/n, n - it * I - 1, m - 1, 0,     \
            k / qk);                                                                            \
    }

OWL_MMQ2_GRP4H_WRAP(owl_mmq2_grp4h_q8_0_j8, GGML_TYPE_Q8_0, 8, 256, 1)
OWL_MMQ2_GRP4H_WRAP(owl_mmq2_grp4h_q5k_j8, GGML_TYPE_Q5_K, 8, 256, 1)
OWL_MMQ2_GRP4H_WRAP(owl_mmq2_grp4h_q6k_j8, GGML_TYPE_Q6_K, 8, 256, 1)

// ============================================================================
// **参数面探针**（2026-12-13 诊断用；10 行、不碰 mul_mat_q）
//
// 判据：多矩阵入口若连「读表 + 写 out_tab[mi]」都不对，卡点在**参数面**
// （AOT cubin / 槽序 / 指针表），不在 GEMM 体内；反之卡点在 GEMM 体。
// 由台子 `gguf_mmq2_dense_bench::gguf_mmq2_plumbing_probe` 调用。
// ============================================================================

// ============================================================================
// **Q8_0 J=8：CTA 内双组 split-K（I=32 / 2 warp 每组，4 warp/CTA）**
//
// 动机：I=64 单组时 n=2048 只给 32 CTA（84 SM 空闲 52 个）；I=32 单组给 64 CTA
// 但每 CTA 只有 2 warp，单 SM 延迟藏不住（台子 352 GB/s 不再涨）。
// 这里仍以 I=32 切 64 个 N tile，但每 CTA 用 4 warp 分两组各算 K 的一半（每组
// 2 warp = 与 I=32/nthreads=64 同构），再在 CTA 内 smem 里归约后写 f16。
// 无全局 scratch、无第二发；f32 分段求和（加法序变，门用 CPU 参考 ≤2e-2）。
// ============================================================================
__device__ __forceinline__ void owl_q8_load_tiles_i32(
    const char * __restrict__ x, int * __restrict__ x_tile, const int kbx0, const int i_max,
    const int stride, const int lw) {
    constexpr ggml_type ty = GGML_TYPE_Q8_0;
    constexpr int I = 32;
    constexpr int nwarps = 2;
    constexpr int warp_size = 32;
    constexpr int sram_stride = 76;
    int * x_qs = (int *) x_tile;
    float * x_df = (float *) (x_tile + 2 * MMQ_TILE_NE_K);
    constexpr int threads_per_row = 32;
    constexpr int nrows = warp_size / threads_per_row;
    const int txi = threadIdx.x % threads_per_row;
    const int kbx = txi / QI8_0;
    const int kqsx = txi % QI8_0;
#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nrows * nwarps) {
        int i = i0 + (nrows == 1 ? lw : lw * nrows + threadIdx.x / threads_per_row);
        i = min(i, i_max);
        const block_q8_0 * bxi = (const block_q8_0 *) x + kbx0 + i * stride + kbx;
        x_qs[i * sram_stride + 0 + txi] = get_int_b2(bxi[0].qs, kqsx);
        x_qs[i * sram_stride + MMQ_TILE_NE_K + txi] =
            get_int_b2(bxi[MMQ_TILE_NE_K / QI8_0].qs, kqsx);
    }
    constexpr int blocks_per_tile_x_row = 2 * MMQ_TILE_NE_K / QI8_0;
    constexpr int rows_per_warp = warp_size / blocks_per_tile_x_row;
    const int kbxd = threadIdx.x % blocks_per_tile_x_row;
#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nwarps * rows_per_warp) {
        int i = i0 + lw * rows_per_warp + threadIdx.x / blocks_per_tile_x_row;
        i = min(i, i_max);
        const block_q8_0 * bxi = (const block_q8_0 *) x + kbx0 + i * stride + kbxd;
        x_df[i * sram_stride + kbxd] = bxi->d;
    }
    (void) ty;
}

__device__ __forceinline__ void owl_q8_vec_dot_i32(const int * __restrict__ x,
                                                   const int * __restrict__ y,
                                                   float * __restrict__ sum, const int k00,
                                                   const int lw) {
    typedef tile<16, 8, int> tile_A;
    typedef tile<8, 8, int> tile_B;
    typedef tile<16, 8, int> tile_C;
    constexpr int sram_stride = 76;
    constexpr int rows_per_warp = 16;
    constexpr int ntx = 1;
    const int * x_qs = (const int *) x;
    const float * x_df = (const float *) x_qs + 2 * MMQ_TILE_NE_K;
    const int * y_qs = (const int *) y + 4;
    const float * y_df = (const float *) y;

    tile_A A[ntx][MMQ_TILE_NE_K / QI8_0];
    float dA[ntx][tile_C::ne / 2][MMQ_TILE_NE_K / QI8_0];
    const int i0 = lw * rows_per_warp;

#pragma unroll
    for (int n = 0; n < ntx; ++n) {
#pragma unroll
        for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QI8_0) {
            const int k0 = k00 + k01;
            load_ldmatrix(A[n][k01 / QI8_0], x_qs + (i0 + n * tile_A::I) * sram_stride + k0,
                          sram_stride);
        }
#pragma unroll
        for (int l = 0; l < tile_C::ne / 2; ++l) {
            const int i = i0 + n * tile_A::I + tile_C::get_i(2 * l);
#pragma unroll
            for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QI8_0) {
                const int k0 = k00 + k01;
                dA[n][l][k01 / QI8_0] = x_df[i * sram_stride + k0 / QI8_0];
            }
        }
    }

#pragma unroll
    for (int j0 = 0; j0 < 8; j0 += ntx * tile_C::J) {
#pragma unroll
        for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QI8_0) {
            tile_B B;
            float dB[tile_C::ne / 2];
            load_generic(B, y_qs + j0 * MMQ_TILE_Y_K + k01, MMQ_TILE_Y_K);
#pragma unroll
            for (int l = 0; l < tile_C::ne / 2; ++l) {
                const int j = j0 + tile_C::get_j(l);
                dB[l] = y_df[j * MMQ_TILE_Y_K + k01 / QI8_1];
            }
#pragma unroll
            for (int n = 0; n < ntx; ++n) {
                tile_C C;
                mma(C, A[n][k01 / QI8_0], B);
#pragma unroll
                for (int l = 0; l < tile_C::ne; ++l) {
                    sum[(j0 / tile_C::J + n) * tile_C::ne + l] +=
                        C.x[l] * dA[n][l / 2][k01 / QI8_0] * dB[l % 2];
                }
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void owl_mmq2_q8_0_j8_dual_k_f16(
    const void * __restrict__ vx, const void * __restrict__ vy, __half * __restrict__ out, int n,
    int m, int k) {
    constexpr int I = 32;
    constexpr int J = 8;
    constexpr int qk = 32;
    constexpr int ne_block = QK8_1_MMQ;
    constexpr int sz = sizeof(block_q8_1_mmq) / sizeof(int);
    constexpr int ITER_BLOCKS = 8; // ITER_K=256 元素 / qk=32
    constexpr int TILE_Y_INTS = 320; // pad(8*36, 64)
    constexpr int TILE_X_INTS = I * 76;
    constexpr int GROUP_INTS = TILE_Y_INTS + TILE_X_INTS; // 2752 ints = 11008 B

    const int it = (int) blockIdx.x;
    if (it * I >= n) {
        return;
    }
    const int lw = (int) (threadIdx.y & 1);
    const int g = (int) (threadIdx.y >> 1);
    const int stride_row_x = k / qk;
    const int kb_total = k / qk;
    const int kb_half = kb_total / 2;
    const int kb_start = g * kb_half;
    const int kb_stop = kb_start + kb_half;

    extern __shared__ int smem[];
    int * tile_y = smem + g * GROUP_INTS;
    int * tile_x = tile_y + TILE_Y_INTS;
    float * red = (float *) (smem + 2 * GROUP_INTS); // 64 lanes*4 floats = 256 floats

    const int ncols_y = ((m + J - 1) / J) * J;
    const int * y = (const int *) vy;
    const char * x = (const char *) vx;
    const int offset_x = it * I * stride_row_x;
    const int i_max = n - it * I - 1;
    float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int kb0 = kb_start; kb0 < kb_stop; kb0 += ITER_BLOCKS) {
        owl_q8_load_tiles_i32(x, tile_x, offset_x + kb0, i_max, stride_row_x, lw);
        {
            const int * by0 = y + ncols_y * (kb0 * qk / ne_block) * sz;
#pragma unroll
            for (int l0 = 0; l0 < J * MMQ_TILE_Y_K; l0 += 64) {
                int l = l0 + lw * 32 + threadIdx.x;
                tile_y[l] = (l < J * MMQ_TILE_Y_K) ? by0[l] : 0;
            }
        }
        __syncthreads();
        owl_q8_vec_dot_i32(tile_x, tile_y, sum, 0, lw);
        __syncthreads();
        {
            const int * by0 = y + ncols_y * ((kb0 * qk / ne_block) * sz + sz);
#pragma unroll
            for (int l0 = 0; l0 < J * MMQ_TILE_Y_K; l0 += 64) {
                int l = l0 + lw * 32 + threadIdx.x;
                tile_y[l] = (l < J * MMQ_TILE_Y_K) ? by0[l] : 0;
            }
        }
        __syncthreads();
        owl_q8_vec_dot_i32(tile_x, tile_y, sum, MMQ_TILE_NE_K, lw);
        __syncthreads();
    }

    const int lane_id = lw * 32 + threadIdx.x; // 0..63
    if (g == 1) {
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            red[lane_id * 4 + l] = sum[l];
        }
    }
    __syncthreads();
    if (g == 0) {
        typedef tile<16, 8, int> tile_C;
        const int i0 = lw * 16;
#pragma unroll
        for (int l = 0; l < tile_C::ne; ++l) {
            const int j = tile_C::get_j(l);
            const int i = i0 + tile_C::get_i(l);
            if (j < m && i < n) {
                float v = sum[l] + red[lane_id * 4 + l];
                out[j * n + it * I + i] = __float2half(v);
            }
        }
    }
}


// ============================================================================
// **Q5_K J=8 双矩阵单发（同激活，打包行输出）**（2026-12-23）
//
// GDN 的 Split 投影 = `in_proj_qkv`（n1=8192）+ `in_proj_z`（n2=4096），
// 两者同 Q5_K / 同 k=2048 / 同激活 xs，旧链发两次 `owl_mmq2_q5k_j8`：
// 第一发 grid=128（84 SM 上 1.52 波，尾 44/84 SM 空转），第二发 grid=64
// （64/84 SM，尾空 20 SM），两次顺序执行共 3 波。本核把两张矩阵拼成一个
// grid=(n1/64+n2/64)=192 的发次，输出打包成 [m, n1+n2]（前 n1 列 = 矩阵1，
// 后 n2 列 = 矩阵2），调用方按 Merged 臂同款从尾段 narrow 出 z。
//
// 逐式契约：每个 CTA 的权重 tile 加载 / vec_dot / 求和序**逐字**复制
// vendor2 DP4A Q5_K（I=64/J=8/4 warp），只多一个“选哪张权重 + 写到行内哪段”
// 的 CTA 级分支 ⇒ 与两发旧链逐位相同（门：q5k_pair bench）。
// 前提：n1 % 64 == 0、n2 % 64 == 0、k % 256 == 0、1<=m<=8。
// ============================================================================
extern "C" __global__ __launch_bounds__(128, 4) void owl_mmq2_q5k_pair_ld_f16(
    const void * __restrict__ vw1, const void * __restrict__ vw2,
    const void * __restrict__ vy, __half * __restrict__ out, int n1, int n2, int m, int k) {
    constexpr int I = 64;
    constexpr int J = 8;
    constexpr int qk = 256;
    extern __shared__ int smem[];
    if ((int) threadIdx.y == 0 && (int) threadIdx.x < J) {
        smem[threadIdx.x] = (int) threadIdx.x; // ids_dst_shared[j] = j
    }
    __syncthreads();

    const int it_split = n1 / I;
    const int bx = (int) blockIdx.x;
    const int mat = (bx >= it_split) ? 1 : 0;
    const int it = mat ? bx - it_split : bx;
    const int n_this = mat ? n2 : n1;
    if (it * I >= n_this) return;
    const int col_base = (mat ? n1 : 0) + it * I;
    const int ld_dst = n1 + n2;
    const int stride_row_x = k / qk;
    const int ncols_y = ((m + J - 1) / J) * J;
    const char * x = (const char *) (mat ? vw2 : vw1);
    const int offset_x = it * I * stride_row_x;
    const int tile_x_max_i = n_this - it * I - 1;
    mul_mat_q_process_tile<GGML_TYPE_Q5_K, J, false, false>(
        x, offset_x, (const int *) vy, smem, out + col_base, nullptr, nullptr,
        stride_row_x, ncols_y, ld_dst, tile_x_max_i, m - 1, 0, k / qk);
}

// ============================================================================
// **Q8_0 J=8 组2 + CTA 内双组 split-K（同激活，arena 输出）**
//
// 生产 shared-expert gate|up（n=512, k=2048, m=3）旧核 `owl_mmq2_grp2_q8_0_j8`
// 只有 grid=(8,1,2)=16 个 CTA（每 CTA 4 warp、I=64），84 SM 大半空闲。
// 本核照单发 Q8_0 dual 的配方：I=32 / block=(32,4)（2 组×2 warp 分 K 半段），
// grid=(n/32,1,2) ⇒ n=512 时 32 CTA / 128 warp（×2），每 CTA 内 smem 归约。
// 输出 arena [2·m, n]：第 z 张写行偏移 z·m·ld_dst（与 grp2 同布局）。
// 前提：n % 32 == 0、n ≤ 4096、k ≥ 512 && k % 512 == 0、m ∈ 1..=8。
// ============================================================================
extern "C" __global__ __launch_bounds__(128, 4) void owl_mmq2_grp2_q8_0_j8_dual_k_f16(
    const void * __restrict__ vw0, const void * __restrict__ vw1,
    const void * __restrict__ vy, __half * __restrict__ out, int n, int m, int k,
    int ld_dst) {
    constexpr int I = 32;
    constexpr int J = 8;
    constexpr int qk = 32;
    constexpr int ne_block = QK8_1_MMQ;
    constexpr int sz = sizeof(block_q8_1_mmq) / sizeof(int);
    constexpr int ITER_BLOCKS = 8;
    constexpr int TILE_Y_INTS = 320;
    constexpr int TILE_X_INTS = I * 76;
    constexpr int GROUP_INTS = TILE_Y_INTS + TILE_X_INTS;

    const int it = (int) blockIdx.x;
    if (it * I >= n) return;
    const int z = (int) blockIdx.z; // 0/1 选矩阵
    const int lw = (int) (threadIdx.y & 1);
    const int g = (int) (threadIdx.y >> 1);
    const int stride_row_x = k / qk;
    const int kb_total = k / qk;
    const int kb_half = kb_total / 2;
    const int kb_start = g * kb_half;
    const int kb_stop = kb_start + kb_half;

    extern __shared__ int smem[];
    int * tile_y = smem + g * GROUP_INTS;
    int * tile_x = tile_y + TILE_Y_INTS;
    float * red = (float *) (smem + 2 * GROUP_INTS);

    const int ncols_y = ((m + J - 1) / J) * J;
    const int * y = (const int *) vy;
    const char * x = (const char *) (z == 0 ? vw0 : vw1);
    const int offset_x = it * I * stride_row_x;
    const int i_max = n - it * I - 1;
    float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int kb0 = kb_start; kb0 < kb_stop; kb0 += ITER_BLOCKS) {
        owl_q8_load_tiles_i32(x, tile_x, offset_x + kb0, i_max, stride_row_x, lw);
        {
            const int * by0 = y + ncols_y * (kb0 * qk / ne_block) * sz;
#pragma unroll
            for (int l0 = 0; l0 < J * MMQ_TILE_Y_K; l0 += 64) {
                int l = l0 + lw * 32 + threadIdx.x;
                tile_y[l] = (l < J * MMQ_TILE_Y_K) ? by0[l] : 0;
            }
        }
        __syncthreads();
        owl_q8_vec_dot_i32(tile_x, tile_y, sum, 0, lw);
        __syncthreads();
        {
            const int * by0 = y + ncols_y * ((kb0 * qk / ne_block) * sz + sz);
#pragma unroll
            for (int l0 = 0; l0 < J * MMQ_TILE_Y_K; l0 += 64) {
                int l = l0 + lw * 32 + threadIdx.x;
                tile_y[l] = (l < J * MMQ_TILE_Y_K) ? by0[l] : 0;
            }
        }
        __syncthreads();
        owl_q8_vec_dot_i32(tile_x, tile_y, sum, MMQ_TILE_NE_K, lw);
        __syncthreads();
    }

    const int lane_id = lw * 32 + (int) threadIdx.x;
    if (g == 1) {
#pragma unroll
        for (int l = 0; l < 4; ++l) red[lane_id * 4 + l] = sum[l];
    }
    __syncthreads();
    if (g == 0) {
        typedef tile<16, 8, int> tile_C;
        const int i0 = lw * 16;
#pragma unroll
        for (int l = 0; l < tile_C::ne; ++l) {
            const int j = tile_C::get_j(l);
            const int i = i0 + tile_C::get_i(l);
            if (j < m && i < n) {
                float v = sum[l] + red[lane_id * 4 + l];
                out[((size_t) z * (size_t) m + (size_t) j) * (size_t) ld_dst +
                    (size_t) (it * I + i)] = __float2half(v);
            }
        }
    }
}

// ============================================================================
// **HC up (Q6_K) + mix + inject + q8_1 侧输出 单核**（2026-12-23）
//
// 旧链（每层 2 个 HC role = 2×）：
//   ① `owl_mmq2_quant_q8_1_d4` 量化 low [T,256]（1 发）
//   ② `owl_mmq2_q6k_j8` 算 up [T,4H]（1 发）
//   ③ `owl_hc_mix_gate_inject_quant_f16` 做 mix + inject + xq（1 发）
// 本核把三发合成一发：每个 CTA 负责 32 列 d 的全部 4 条 stream（128 行 Q6_K
// 权重，分两个 I=64 tile），在寄存器/smem 里直接得到 4 个 c 的 up 值，按旧链
// 同式做 mix/quant；inject 仍走独立 CTA 段（block=256 的归约树与旧核逐位同）。
//
// 逐位契约：
//   * low 的 q8_1 D4 量化式与 `owl_mmq2::quant_body<false,false>` 逐式相同；
//   * 权重 tile 布局/`vec_dot_q6_K_q8_1_dp4a` 直接复用 vendor2（J=8 / I=64 /
//     128 线程 / occupancy=2 档），每个输出行/ token 的求和序不变；
//   * mix 的 c 升序 fma、`__expf`、f16 舍入与 `hc_mix_gate_inject_quant` 相同；
//   * xq 的 warp 32-lane xor 归约与 `hc_mix_gate_inject_quant` 相同；
//   * inject 的 per-thread fma 序 + warp/跨 warp 归约树与旧核相同。
// 前提：k==256、h%32==0、hc==4、1<=t<=8（J=8 窗）。
// ============================================================================
__device__ __forceinline__ float owl_hc_q6k_warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, off);
    }
    return v;
}

// 与 `ggml_cuda_mmq_load_tiles_q6_K<Q6_K,8,false>` 逐式相同，只把行 i 映射到
// (c = c_base + i/32, d = d0 + i%32)，并用 `gy`（组内 warp 0..3）取代 threadIdx.y。
__device__ __forceinline__ void owl_hc_q6k_load_tile(
    const block_q6_K * __restrict__ w, int * __restrict__ x_tile,
    int h, int d0, int c_base, int gy) {
    constexpr int I = 64;
    constexpr int nwarps = 4;
    constexpr tile_x_sizes txs = mmq_get_dp4a_tile_x_sizes(GGML_TYPE_Q6_K, I);
    int * x_qs = (int *) x_tile;
    float * x_df = (float *) (x_qs + txs.qs);
    int * x_sc = (int *) (x_df + txs.dm);
    const int txi = (int) threadIdx.x;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nwarps) {
        const int i = i0 + gy;
        const int c = c_base + (i >> 5);
        const int d = d0 + (i & 31);
        const block_q6_K * bxi = w + (size_t) c * (size_t) h + (size_t) d;

        const int ql = get_int_b2(bxi->ql, txi);
        const int ql0 = (ql >> 0) & 0x0F0F0F0F;
        const int ql1 = (ql >> 4) & 0x0F0F0F0F;

        const int qh = get_int_b2(bxi->qh, (QI6_K / 4) * (txi / (QI6_K / 2)) + txi % (QI6_K / 4));
        const int qh0 = ((qh >> ((txi & 0x08) >> 2)) << 4) & 0x30303030;
        const int qh1 = (qh >> ((txi & 0x08) >> 2)) & 0x30303030;

        const int kq0 = 2 * txi - txi % (QI6_K / 2) + 0;
        const int kq1 = 2 * txi - txi % (QI6_K / 2) + QI6_K / 2;

        x_qs[i * (2 * MMQ_TILE_NE_K + 1) + kq0] = __vsubss4(ql0 | qh0, 0x20202020);
        x_qs[i * (2 * MMQ_TILE_NE_K + 1) + kq1] = __vsubss4(ql1 | qh1, 0x20202020);
    }

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nwarps * 32) {
        const int i = (i0 + gy * 32 + (int) threadIdx.x) % I;
        const int c = c_base + (i >> 5);
        const int d = d0 + (i & 31);
        const block_q6_K * bxi = w + (size_t) c * (size_t) h + (size_t) d;
        x_df[i * (MMQ_TILE_NE_K / QI6_K) + i / QI6_K] = bxi->d;
    }

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nwarps * 8) {
        const int i = (i0 + gy * 8 + (int) threadIdx.x / 4) % I;
        const int c = c_base + (i >> 5);
        const int d = d0 + (i & 31);
        const block_q6_K * bxi = w + (size_t) c * (size_t) h + (size_t) d;
        x_sc[i * (MMQ_TILE_NE_K / 8) + i / 8 + (int) threadIdx.x % (MMQ_TILE_NE_K / 8)] =
            get_int_b2(bxi->scales, (int) threadIdx.x % (QI6_K / 8));
    }
}

// 与 `ggml_cuda_mmq_vec_dot_q6_K_q8_1_dp4a<Q6_K,8,false>` 逐式相同，
// 但用组内 `gy`（0..3）代替 threadIdx.y，允许 8 warp 的 CTA 并行算两个 tile。
__device__ __forceinline__ void owl_hc_q6k_vec_dot(
    const int * __restrict__ x, const int * __restrict__ y,
    float * __restrict__ sum, const int k00, int gy) {
    constexpr int J = 8;
    constexpr int nwarps = 4;
    constexpr int I = 64;
    constexpr tile_x_sizes txs = mmq_get_dp4a_tile_x_sizes(GGML_TYPE_Q6_K, I);
    const int * x_qs = (const int *) x;
    const float * x_df = (const float *) x_qs + txs.qs;
    const int * x_sc = (const int *) x_df + txs.dm;
    const int * y_qs = (const int *) y + 4;
    const float * y_df = (const float *) y;

    for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QR6_K * VDR_Q6_K_Q8_1_MMQ) {
        const int k0 = k00 + k01;
#pragma unroll
        for (int j0 = 0; j0 < J; j0 += nwarps) {
            const int j = j0 + gy;
#pragma unroll
            for (int i0 = 0; i0 < I; i0 += 32) {
                const int i = i0 + (int) threadIdx.x;
                const int8_t * sc = ((const int8_t *) &x_sc[i * (MMQ_TILE_NE_K / 8) + i / 8 + k0 / 16]);
                sum[j0 / nwarps * I / 32 + i0 / 32] += vec_dot_q6_K_q8_1_impl_mmq(
                    &x_qs[i * (QR6_K * MMQ_TILE_NE_K + 1) + k0],
                    &y_qs[j * MMQ_TILE_Y_K + k01], sc,
                    x_df[i * (MMQ_TILE_NE_K / QI6_K) + i / QI6_K],
                    &y_df[j * MMQ_TILE_Y_K + k01 / QI8_1]);
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 1) void owl_gguf_hc_up_mix_q6k_f16(
    const __half * __restrict__ xn,       // [T,4H] —— **必须先求值**（其生产者同时写
                                          // 侧输出 normed_xq；low/down 读它，见下）
    const __half * __restrict__ low,      // [T,256]
    const void * __restrict__ w_up,       // Q6_K [4H,256]
    const __half * __restrict__ winj,     // [4,4H]
    __half * __restrict__ inj,            // [4,T] inout
    void * __restrict__ xq,               // [T,H/32*36] inout
    int t, int h, int k,
    __half * __restrict__ out) {          // [T,H]
    constexpr int HC = 4;
    constexpr int DBLK = 32;
    constexpr int J = 8;
    constexpr int TILE_INTS = 64 * 76;
    constexpr int Y_INTS = 2 * J * 36;
    const int n_blocks = h / DBLK;
    const int bx = (int) blockIdx.x;
    const int tid = (int) threadIdx.y * 32 + (int) threadIdx.x;

    __shared__ int tile_x[2 * TILE_INTS];
    __shared__ int y_q8[Y_INTS];
    __shared__ __half up_s[HC * J * DBLK];
    __shared__ float red[8];

    if (k != 256 || (h % DBLK) != 0 || t < 1 || t > J) __trap();

    // ---- inject 独立 CTA（与 hc_mix_gate_inject 的 inject 段逐位同）----
    if (bx >= n_blocks) {
        const int task = bx - n_blocks;
        if (task >= HC * t) return;
        const int ci = task % HC;
        const int token = task / HC;
        const int lane = (int) threadIdx.x;
        const int warp = (int) threadIdx.y;
        const size_t nvec = (size_t) h & ~(size_t) 7;
        float acc = 0.0f;
        const __half * xrow = xn + (size_t) token * (size_t) (HC * h);
        const __half * wbase = winj + (size_t) ci * (size_t) (HC * h);
        for (int s = 0; s < HC; ++s) {
            const __half * x = xrow + (size_t) s * (size_t) h;
            const __half * ws = wbase + (size_t) s * (size_t) h;
            const bool aligned = ((((unsigned long long) x | (unsigned long long) ws) & 15ull) == 0ull);
            if (aligned) {
                for (size_t i = (size_t) tid * 8; i < nvec; i += (size_t) 256 * 8) {
                    const uint4 vx = *reinterpret_cast<const uint4 *>(x + i);
                    const uint4 vw = *reinterpret_cast<const uint4 *>(ws + i);
                    const __half * hx = reinterpret_cast<const __half *>(&vx);
                    const __half * hw = reinterpret_cast<const __half *>(&vw);
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        acc = fmaf(__half2float(hx[e]), __half2float(hw[e]), acc);
                    }
                }
                for (size_t i = nvec + (size_t) tid; i < (size_t) h; i += (size_t) 256) {
                    acc = fmaf(__half2float(x[i]), __half2float(ws[i]), acc);
                }
            } else {
                for (size_t i = (size_t) tid; i < (size_t) h; i += (size_t) 256) {
                    acc = fmaf(__half2float(x[i]), __half2float(ws[i]), acc);
                }
            }
        }
        acc = owl_hc_q6k_warp_sum(acc);
        if (lane == 0) red[warp] = acc;
        __syncthreads();
        if (tid == 0) {
            float sum = 0.0f;
            for (int i = 0; i < 8; ++i) sum += red[i];
            const float inv = 1.0f / (float) HC;
            inj[(size_t) ci * (size_t) t + (size_t) token] =
                __float2half(2.0f / (1.0f + __expf(-sum * inv)));
        }
        return;
    }

    // ---- low [T,256] → q8_1_mmq D4（与 quant_body<false,false> 逐式同）----
    // 256 线程 = 4 rows × 64 threads；两批覆盖 8 个 J 行（>=t 的行写零）。
    for (int rb = 0; rb < J; rb += 4) {
        const int row = rb + (tid >> 6);
        const int ltid = tid & 63;
        const int i0 = ltid * 4;
        const int kb = i0 >> 7;
        const int iqs = i0 & 127;
        int * dst = &y_q8[(kb * J + row) * 36];
        char * qs = reinterpret_cast<char *>(dst + 4);
        float * d4 = reinterpret_cast<float *>(dst);
        if (row >= t) {
            *reinterpret_cast<char4 *>(qs + iqs) = make_char4(0, 0, 0, 0);
            if ((iqs & 31) == 0) d4[iqs >> 5] = 0.0f;
        } else {
            const __half * x = low + (size_t) row * (size_t) k + i0;
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(x + 0));
            const float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(x + 2));
            float amax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4, 32));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2, 32));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1, 32));
            const float d_inv = amax > 0.0f ? 127.0f / amax : 0.0f;
            const float d = amax > 0.0f ? amax / 127.0f : 0.0f;
            const char4 q = make_char4(
                (signed char) roundf(f0.x * d_inv), (signed char) roundf(f0.y * d_inv),
                (signed char) roundf(f1.x * d_inv), (signed char) roundf(f1.y * d_inv));
            *reinterpret_cast<char4 *>(qs + iqs) = q;
            if ((iqs & 31) == 0) d4[iqs >> 5] = d;
        }
    }
    __syncthreads();

    // ---- 两 tile 并发 × 64 行 Q6_K（8 warp = 两组 4 warp；每 tile = 2 stream × 32 列）----
    const block_q6_K * wq = reinterpret_cast<const block_q6_K *>(w_up);
    const int d0 = bx * DBLK;
    const int group = (int) threadIdx.y >> 2;   // 0/1
    const int gy = (int) threadIdx.y & 3;       // 组内 warp 0..3
    int * my_tile = &tile_x[group * TILE_INTS];
    owl_hc_q6k_load_tile(wq, my_tile, h, d0, group * 2, gy);
    __syncthreads();
    {
        float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        owl_hc_q6k_vec_dot(my_tile, y_q8, sum, 0, gy);
        owl_hc_q6k_vec_dot(my_tile, y_q8 + J * 36, sum, MMQ_TILE_NE_K, gy);
        const int x = (int) threadIdx.x;
#pragma unroll
        for (int j0 = 0; j0 < J; j0 += 4) {
            const int j = j0 + gy;
            if (j < t) {
                const int base = (j0 / 4) * 2;
                up_s[((group * 2 + 0) * J + j) * DBLK + x] = __float2half(sum[base + 0]);
                up_s[((group * 2 + 1) * J + j) * DBLK + x] = __float2half(sum[base + 1]);
            }
        }
    }
    __syncthreads();

    // ---- mix + xq 侧输出（每 token 一个 warp；lane = 32 列块）----
    const int token = (int) threadIdx.y;
    if (token < t) {
        const int dl = (int) threadIdx.x;
        const int d = d0 + dl;
        const float inv = 1.0f / (float) HC;
        float acc = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            const float u = __half2float(up_s[(c * J + token) * DBLK + dl]);
            const float gate = 1.0f / (1.0f + __expf(-u));
            const float xv = __half2float(xn[(size_t) token * (size_t) (HC * h) +
                                             (size_t) c * (size_t) h + (size_t) d]);
            acc = fmaf(xv, gate, acc);
        }
        const __half oh = __float2half(acc * inv);
        out[(size_t) token * (size_t) h + (size_t) d] = oh;

        const float xi = __half2float(oh);
        float amax = fabsf(xi);
        float sumq = xi;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off, 32));
            sumq += __shfl_xor_sync(0xffffffffu, sumq, off, 32);
        }
        const float dq = amax / 127.0f;
        const int8_t q = amax == 0.0f ? 0 : (int8_t) roundf(xi / dq);
        char * xb = reinterpret_cast<char *>(xq) +
                    ((size_t) token * (size_t) (h / 32) + (size_t) (d >> 5)) * 36;
        xb[4 + (d & 31)] = (char) q;
        if ((d & 31) == 0) {
            __half * ds = reinterpret_cast<__half *>(xb);
            ds[0] = __float2half(dq);
            ds[1] = __float2half(sumq);
        }
    }
}
