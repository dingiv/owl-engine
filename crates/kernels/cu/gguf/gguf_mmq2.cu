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

} // namespace owl_mmq2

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
// ② 内核 wrapper:8 个(type × J)。`fallback=false` 恒(分派门: n % 128 == 0)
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
extern "C" __global__ void owl_mmq2_mm_probe(const int * __restrict__ cta_mat,
                                             const int * __restrict__ cta_tile,
                                             __half * const * __restrict__ out_tab) {
    const int g = (int) blockIdx.x;
    const int mi = cta_mat[g];
    const int it = cta_tile[g];
    // 落点 = out_tab[mi] 的第 (it*64) 个 half（与 mm 档的 tile 几何一致）
    __half * dst = out_tab[mi];
    dst[it * 64] = __float2half(1.0f);
}
