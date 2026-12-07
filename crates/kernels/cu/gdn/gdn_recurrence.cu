// ============================================================================
// GDN 核族:gated delta rule prefill varlen gqa(<T,128,8> 同体)(2026-10-13 C 轮自 cu/owl/gdn.cu 按**算子族**拆出 ——
// 一算子一 `.cu`,与 ops/gdn.rs 的声明对望)。
//
// 溯源:repos/attention.rs/src/kernels/src/gdn.cu 模板体显式展开(nvrtc 禁
// host launcher;旧世界 GDN_GATING_KERNEL 宏模式同款)。
//
// dtype 律:激活 half → float 计算 → half 写;**rec/conv state 恒 f32**
// (上游同款 + HF/vLLM/xinfer 三方先例);slots 恒 f32 数值过线(契约 5,
// 上游 i64 已适配);输出块固定末参(槽序契约 4);标量 i32 与 Arg::I32
// 严格对位(禁止 unsigned int)。数学与 f32 版逐式同源(移植不失真由
// 金标对拍背书)。
//
// ============================================================================
// ★ 2026-10-19 布局重写(`_cols2` 快路;P1.4)—— 逐位相同,1.61×
//
// 判据来源:`tools/gdn-rec-probe.cu` 的归因阶梯(`docs/arch/TP2-实录卷.md` §68)。
// 现役形(V0)1.74 µs/token 里 **81% 是布局税,不是算术**:
//
// | 项 | µs/token | 病根 |
// |---|---:|---|
// | 两次 32-lane 归约 | 0.42 | 一列一 warp ⇒ 归约开销按列重复 |
// | q/k 标量装载 | 0.45 | 块内 8 warp 各读一遍同一份 256B |
// | 单 lane 2B 写 out | 0.18 | 每 token 一条 2B,32B sector 摊薄 |
// | `__syncthreads()` | 0.24 | warp 之间**零数据依赖**,barrier 纯税 |
//
// 新形(记 `_cols2`):**一个 warp 管 2 个相邻 v 列**
//   · 归约:2 列共用一次 32-lane 归约树(每列 2.5 次 shfl vs 10);
//   · q/k:同一份 q/k 摊给 2 列(块内冗余 ÷2);**无 shared / 无 barrier**;
//   · g/beta 是**每 head 一个标量** ⇒ 每 token 只取 1 次(原来每列都取);
//   · out:2 列合成 **4B** 一条写;寄存器预取深度 2(q/k/v/g/beta 全提前)。
//
// **算术序逐位不变**:每列的 r 循环序、`__shfl_down_sync` 的 5 步树、
// fma 次序全都没动 ⇒ 判据是 `out`/`state` 与旧形**逐字节相同**
// (`tools/gdn-rec-probe.cu` 的 `check` 臂 + 生产 `gdn_*_golden` 全绿)。
// 实测(3080 单卡,nv=24/nk=8,T=1024):1.749 → **1.087 µs/token**。
//
// 形状门:**kd == 128 且 vd 为 8·C 的整数倍** 才走快路(4 行/线 + 2 列/块的索引
// 前提 + CTA 级合并存取要求列块整块覆盖),其余形状回落到原形(逐字保留,行为零变化);
// grid 由 `driver::gdn::recurrence_varlen_gqa` 按同一个谓词选(快路 `ceil(vd/(8·C))`,
// 原形 `ceil(vd/8)`)。
// ============================================================================
// ★ 2026-12-10 夜：**状态存取改 CTA 级合并**（判据 = 42:00 ncu + 微核拆账）
//
// ncu 判据（decode/verify 档，T≤8）：本核 **810 µs/步（57 发 × 14.2 µs）**，
// DRAM 23.8% / SM 12.3% / L2 44.6% / achieved occupancy 35.5% / waves 0.76
// ⇒ 延迟绑，不是带宽墙。`crates/kernels/tests/gdn_rec_geom_probe.rs` 把 14.2 µs
// 拆开（2 MB state/发，grid=(8,32) block=(32,8)）：
//
// | 段 | µs/发 | 备注 |
// |---|---:|---|
// | 空核（同 grid/block） | 2.16 | 发射 + 波尾地板 |
// | 只装（8B @ 512B 跨距） | 4.01 | 读侧被 L1 跨 warp 合并救住 |
// | **装 + 写（同上）** | **10.30** | **写回是凶手**：2 MB 写 = 330 GB/s |
// | 装 + 写（32B/线 行段形） | 4.52 | smem 换手后的目标形 |
// | 装 + 写（转置 [v][k] 4B 合并） | 2.69 | 布局若可转置的极限（未采纳） |
//
// 病根：[k][v] 布局下「lane = k 行」⇒ 一条 warp 指令打 **32 个不同 sector**，
// 写回尤其亏。布局是全栈契约（chunked 臂 / decode_step / 槽几何）⇒ **不动布局**，
// 在核内**经 smem 换手**成 (row, span) 映射：一线程 8 个相邻 float（32B 整 sector）。
// 算术序零改动 ⇒ 判据仍是 `out`/`state` **逐字节相同**（本台 OWL_GDN_REF_DUMP
// 跨版本落盘 + 生产 gdn goldens 双钉）。
//
// 同一轮几何重扫（同台，T=1/2/5/8，变体全逐字节相同）：
//   C=2/W=8 → 12.62/13.25/16.58/20.35；C=2/W=4 → 10.74/11.41/14.40/17.43（优）；
//   C=2/W=2 → 11.00/11.44/14.27/17.46；C=1 → 21.7（**差**：q/k 冗余 ×2、无列间 ILP）；
//   C=4 → 23.0（warps 只剩 1/4）；prefetch 1/3 无益。
// ============================================================================

#include <cuda_fp16.h>

__device__ __forceinline__ float gdn16_to_float(__half x) { return __half2float(x); }
__device__ __forceinline__ __half gdn16_from_float(float x) { return __float2half(x); }
__device__ __forceinline__ float gdn16_warp_reduce_sum(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return __shfl_sync(0xffffffff, val, 0);
}

/// 快路:一个 warp 管几个相邻 v 列。
/// **2026-12-10 夜改 2 → 4**：状态存取改成 CTA 级合并后，旧结论（C=4 掉速）
/// 失效 —— 那次是「每 lane 4 个 float4 @ 512B 跨距」把 32 个 sector 打满，与
/// 本次的换手存取不是同一回事。重扫（T=1/2/5/8，全部逐字节相同）：
///   C=2/W=8 → 8.20/9.20/13.44/17.34；**C=4/W=4 → 7.45/8.51/12.04/15.63**；
///   C=4/W=8 → 7.44/8.58/12.41/15.78；C=4/W=2 → 8.39/9.38/12.65/15.99。
/// C=4 的真实好处：每 lane 4 列 ⇒ 归约/装载指令按列摊薄（列间 ILP 4）。
/// 代价：72 reg（vs 62）、warp 数减半（1024）—— T≤8 档仍净赚。
#define OWL_GDN16_COLS_PER_WARP 4
/// 快路:每块 warp 数（同一次重扫：W=4 让 CTA 落位 3→6 块/SM）。
/// **CTA 列宽 = W·C 必须 ≥ 32B 整块**（smem 换手前提，static_assert 钉住）。
/// ⚠️ 与 legacy 的 `OWL_GDN16_WARPS_PER_BLOCK` **必须分开**：legacy 的列步长 =
/// 每块 warp 数（一 warp 一列），快路是 W·C；driver 按 fast/legacy 分别发
/// block.y 与 grid 步长。混用一个宏会静默错覆盖（2026-12-10 夜一门抓过：
/// vd=32 只覆一半，后半输出全 0）。
#define OWL_GDN16_FAST_WARPS 4
/// legacy 体:每块 warp 数（一 warp 一列 ⇒ 列步长 = 本值；**别改**，driver 同步）
#define OWL_GDN16_WARPS_PER_BLOCK 8
/// 快路:寄存器预取深度(2/3/4 实测 1.087/1.096/1.155 ⇒ 取 2)
#define OWL_GDN16_PREFETCH 2
/// 快路支持的最大行/线（= kd/32；kd ∈ {128, 256} ⇒ 4 / 8）
#define OWL_GDN16_MAX_ROWS 8

// ============================================================================
// 快路体(2026-10-19;逐位等价于原形)
// ============================================================================
template <int ROWS>
__device__ __forceinline__ void gdn_rec_cols2(
    const __half *__restrict__ q, const __half *__restrict__ k, const __half *__restrict__ v,
    const __half *__restrict__ g, const __half *__restrict__ beta,
    const float *__restrict__ state, float *__restrict__ state_out,
    const float *__restrict__ slots, const float *__restrict__ cu_seqlens, size_t batch,
    size_t nv, size_t nk, size_t kd, size_t vd, float q_scale, __half *__restrict__ out) {
    constexpr int C = OWL_GDN16_COLS_PER_WARP;
    constexpr int D = OWL_GDN16_PREFETCH;
    // **行/线 = kd/32**（2026-12-07 结构性放开）：旧版写死 4（= kd 128），
    // Qwen4 的 kd=256 因此整条回落"原形体"（1.37 ms/层 ≈ 3× Strata）。
    //
    // ⚠️ **必须是模板常量**（不能是运行时 `kd/32`）：`s[ROWS][C]` 是寄存器数组，
    // 动态下标会让它整体掉进 local memory —— 实测 kd=256 用运行时行数比原形体
    // 还慢 25%（1560 vs 2106 tok/s）。
    static_assert(ROWS == 4 || ROWS == 8, "GDN 快路只实例化 kd=128/256");
    constexpr int rows_per_lane = ROWS;
    const int lane = threadIdx.x;
    const int warp_id = threadIdx.y;
    const int vcol0 = (blockIdx.x * OWL_GDN16_FAST_WARPS + warp_id) * C;
    if (vcol0 >= (int)vd) return;
    const int seq_head = blockIdx.y;
    if (seq_head >= batch * nv) return;
    const int seq_idx = seq_head / nv;
    const int v_head_idx = seq_head % nv;
    const int k_head_idx = v_head_idx / (int)(nv / nk);
    const int slot = (int)slots[seq_idx];
    if (slot < 0) return;
    const int start = (int)cu_seqlens[seq_idx];
    const int end = (int)cu_seqlens[seq_idx + 1];
    const int seq_len = end - start;
    if (seq_len <= 0) return;

    const int ts_qk = (int)(nk * kd);
    const int ts_v = (int)(nv * vd);
    const __half *q_base = q + (size_t)start * ts_qk + (size_t)k_head_idx * kd + (size_t)lane;
    const __half *k_base = k + (size_t)start * ts_qk + (size_t)k_head_idx * kd + (size_t)lane;
    const __half *v_base = v + (size_t)start * ts_v + (size_t)v_head_idx * vd + vcol0;
    const __half *g_base = g + (size_t)start * nv + v_head_idx;
    const __half *bt_base = beta + (size_t)start * nv + v_head_idx;
    __half *out_base = out + (size_t)start * ts_v + (size_t)v_head_idx * vd + vcol0;
    const float *st = state + ((size_t)slot * nv + (size_t)v_head_idx) * kd * vd + vcol0;
    float *st_out = state_out + ((size_t)slot * nv + (size_t)v_head_idx) * kd * vd + vcol0;

    // ── 状态装载/写回:**CTA 级合并存取**(2026-12-10 夜;判据见文件头「状态存取账」)──
    // 旧形:每 lane 沿 k 行跨 vd 取 C 列(8B @ 512B 跨距)⇒ 一条指令打 32 个不同
    // sector;微核实测 2 MB 读 + 2 MB 写 = 10.3 µs(同体积合并形 2.7 / 空核 2.2)。
    // 布局 [k][v] 是全栈契约不能动 ⇒ 核内**经 smem 换手**:
    //   装:线程 (row, span) 取 8 个相邻 float(32B = 整 sector)→ smem
    //   用:lane 按 (r·32+lane) 行取回(smem 行距 +1 ⇒ bank 无冲突)
    //   写:回 smem → 同一 (row, span) 映射合并写出
    // **算术序零改动**:进计算的 s[r][c] 与旧形逐位相同 ⇒ 逐字节门不变。
    //
    // ⚠️ barrier 在场 ⇒ 三个早退(vcol0≥vd / slot<0 / seq_len≤0)必须**全 CTA 一致**:
    //   后两个由 blockIdx.y 决定(天然一致);第一个由路由谓词
    //   `vd % (8·C) == 0` 保证**永不触发**(driver 的 grid.x = vd/(8·C))。
    constexpr int NROW = 32 * ROWS;              // = kd(快路恒 128)
    constexpr int COLSPAN = OWL_GDN16_FAST_WARPS * C; // CTA 列宽(floats)
    // 每线程 8 个相邻 float(32B = 整 sector)⇒ 行内线程数 = COLSPAN/8
    static_assert(COLSPAN % 8 == 0, "CTA 列宽必须是 32B 整块(smem 换手前提)");
    constexpr int TPR = COLSPAN / 8;             // 行内线程数
    constexpr int ROWS_PER_ITER = (32 * OWL_GDN16_FAST_WARPS) / TPR;
    const int tt = warp_id * 32 + lane;
    const int coli = warp_id * C;                // 本 warp 的 CTA 内列起点
    const size_t scol0 = (size_t)blockIdx.x * COLSPAN; // CTA 列块起点
    __shared__ float sbuf[NROW][COLSPAN + 1];
#pragma unroll
    for (int r0 = 0; r0 < NROW; r0 += ROWS_PER_ITER) {
        const int row = r0 + tt / TPR;
        if (row < NROW) {
            const int span = (tt % TPR) * 8;
            const float *g = st - (size_t)vcol0 + (size_t)row * vd + scol0 + span;
            const float4 a = *reinterpret_cast<const float4*>(g);
            const float4 b = *reinterpret_cast<const float4*>(g + 4);
            float *d = &sbuf[row][span];
            d[0] = a.x; d[1] = a.y; d[2] = a.z; d[3] = a.w;
            d[4] = b.x; d[5] = b.y; d[6] = b.z; d[7] = b.w;
        }
    }
    __syncthreads();
    // 状态分片:lane 持 4 个 k 行 × C 列(**寻址与原形逐字同**:r*32+lane 行)
    float s[ROWS][C];
#pragma unroll
    for (int r = 0; r < rows_per_lane; ++r) {
#pragma unroll
        for (int c = 0; c < C; ++c) s[r][c] = sbuf[r * 32 + lane][coli + c];
    }
    __syncthreads();                             // 寄存器已就位,sbuf 可复用

    __half qr[D][ROWS], kr[D][ROWS], vr[D][C], gr[D], br[D];

#define OWL_GDN16_LOAD(stage, tok)                                                              \
    do {                                                                                        \
        if ((tok) < seq_len) {                                                                  \
            const size_t o = (size_t)(tok) * ts_qk;                                             \
            _Pragma("unroll") for (int r = 0; r < rows_per_lane; ++r) {                         \
                qr[stage][r] = q_base[o + (size_t)r * 32];                                      \
                kr[stage][r] = k_base[o + (size_t)r * 32];                                      \
            }                                                                                   \
            const size_t ov = (size_t)(tok) * ts_v;                                             \
            _Pragma("unroll") for (int c = 0; c < C; ++c) vr[stage][c] = v_base[ov + c];        \
            gr[stage] = g_base[(size_t)(tok) * nv];                                             \
            br[stage] = bt_base[(size_t)(tok) * nv];                                            \
        }                                                                                       \
    } while (0)

#define OWL_GDN16_COMPUTE(stage, tok)                                                           \
    do {                                                                                        \
        const float decay = expf(gdn16_to_float(gr[stage]));                                    \
        const float beta_t = gdn16_to_float(br[stage]);                                         \
        float kv[C];                                                                            \
        _Pragma("unroll") for (int c = 0; c < C; ++c) kv[c] = 0.0f;                             \
        _Pragma("unroll") for (int r = 0; r < rows_per_lane; ++r) {                             \
            const float k_v = gdn16_to_float(kr[stage][r]);                                     \
            _Pragma("unroll") for (int c = 0; c < C; ++c) {                                     \
                s[r][c] *= decay;                                                               \
                kv[c] = __fmaf_rn(s[r][c], k_v, kv[c]);                                         \
            }                                                                                   \
        }                                                                                       \
        _Pragma("unroll") for (int c = 0; c < C; ++c) kv[c] = gdn16_warp_reduce_sum(kv[c]);     \
        float delta[C], y[C];                                                                   \
        _Pragma("unroll") for (int c = 0; c < C; ++c) {                                         \
            delta[c] = (gdn16_to_float(vr[stage][c]) - kv[c]) * beta_t;                         \
            y[c] = 0.0f;                                                                        \
        }                                                                                       \
        _Pragma("unroll") for (int r = 0; r < rows_per_lane; ++r) {                             \
            const float k_v = gdn16_to_float(kr[stage][r]);                                     \
            const float q_v = gdn16_to_float(qr[stage][r]) * q_scale;                           \
            _Pragma("unroll") for (int c = 0; c < C; ++c) {                                     \
                s[r][c] = __fmaf_rn(k_v, delta[c], s[r][c]);                                    \
                y[c] = __fmaf_rn(s[r][c], q_v, y[c]);                                           \
            }                                                                                   \
        }                                                                                       \
        _Pragma("unroll") for (int c = 0; c < C; ++c) y[c] = gdn16_warp_reduce_sum(y[c]);       \
        if (lane == 0) {                                                                        \
            _Pragma("unroll") for (int c = 0; c < C; ++c)                                       \
                out_base[(size_t)(tok) * ts_v + c] = gdn16_from_float(y[c]);                    \
        }                                                                                       \
    } while (0)

#pragma unroll
    for (int d = 0; d < D; ++d) OWL_GDN16_LOAD(d, d);
    int t0 = 0;
    for (; t0 + D <= seq_len; t0 += D) {
#pragma unroll
        for (int stg = 0; stg < D; ++stg) {
            OWL_GDN16_COMPUTE(stg, t0 + stg);
            OWL_GDN16_LOAD(stg, t0 + stg + D);
        }
    }
    for (int t = t0; t < seq_len; ++t) {  // 尾 ≤ D-1 个 token(内联装载,可忽略)
        OWL_GDN16_LOAD(0, t);
        OWL_GDN16_COMPUTE(0, t);
    }
#undef OWL_GDN16_LOAD
#undef OWL_GDN16_COMPUTE

    // 写回:寄存器 → smem → **合并写出**(与装载同一 (row, span) 映射)
#pragma unroll
    for (int r = 0; r < rows_per_lane; ++r) {
#pragma unroll
        for (int c = 0; c < C; ++c) sbuf[r * 32 + lane][coli + c] = s[r][c];
    }
    __syncthreads();
#pragma unroll
    for (int r0 = 0; r0 < NROW; r0 += ROWS_PER_ITER) {
        const int row = r0 + tt / TPR;
        if (row < NROW) {
            const int span = (tt % TPR) * 8;
            float *g = st_out - (size_t)vcol0 + (size_t)row * vd + scol0 + span;
            const float *d = &sbuf[row][span];
            *reinterpret_cast<float4*>(g) =
                make_float4(d[0], d[1], d[2], d[3]);
            *reinterpret_cast<float4*>(g + 4) =
                make_float4(d[4], d[5], d[6], d[7]);
        }
    }
}

// ============================================================================
// 原形体(**逐字保留**;非快路形状回落用 —— 行为与 2026-10-13 版完全相同)
// grid = (ceil(vd/8), batch·HV) × (32,8);t 循环核内,q/k 双缓冲 shared,
// s_shard 每线寄存器分片(KD≤128 → 4 行/线);warp_reduce 归约。
// ============================================================================
__device__ __forceinline__ void gdn_rec_legacy(
    const __half *__restrict__ q, const __half *__restrict__ k, const __half *__restrict__ v,
    const __half *__restrict__ g, const __half *__restrict__ beta,
    const float *__restrict__ state, float *__restrict__ state_out,
    const float *__restrict__ slots, const float *__restrict__ cu_seqlens, size_t batch,
    size_t nv, size_t nk, size_t kd, size_t vd, float q_scale, __half *__restrict__ out) {
    constexpr int BK = 128;
    constexpr int WARPS_PER_BLOCK = OWL_GDN16_WARPS_PER_BLOCK;
    constexpr int GDN_WARP_SIZE = 32;
    constexpr int ROWS_PER_LANE = (BK + GDN_WARP_SIZE - 1) / GDN_WARP_SIZE;

    const int seq_head = blockIdx.y;
    const int lane = threadIdx.x;
    const int warp_id = threadIdx.y;
    const int v_idx = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    if (seq_head >= batch * nv) return;

    const int seq_idx = seq_head / nv;
    const int v_head_idx = seq_head % nv;
    const int kv_group = nv / nk;
    const int k_head_idx = v_head_idx / kv_group;
    const int slot = (int)slots[seq_idx];
    if (slot < 0) return;

    const int start = (int)cu_seqlens[seq_idx];
    const int end = (int)cu_seqlens[seq_idx + 1];
    const int seq_len = end - start;
    if (seq_len <= 0) return;

    const int token_stride_qk = nk * kd;
    const int token_stride_v = nv * vd;
    const int token_stride_g = nv;

    const __half *q_base = q + (size_t)start * token_stride_qk + (size_t)k_head_idx * kd;
    const __half *k_base = k + (size_t)start * token_stride_qk + (size_t)k_head_idx * kd;
    const __half *v_base = v + (size_t)start * token_stride_v + (size_t)v_head_idx * vd;
    const __half *g_base = g + (size_t)start * token_stride_g + v_head_idx;
    const __half *beta_base = beta + (size_t)start * token_stride_g + v_head_idx;
    __half *out_base = out + (size_t)start * token_stride_v + (size_t)v_head_idx * vd;

    __shared__ float q_buf[2][BK];
    __shared__ float k_buf[2][BK];
    __shared__ float scalars[2][2];

    const bool v_valid = (v_idx < vd);
    const float *state_head = v_valid
        ? state + ((size_t)slot * nv + v_head_idx) * kd * vd
        : nullptr;
    float *state_head_out = v_valid
        ? state_out + ((size_t)slot * nv + v_head_idx) * kd * vd
        : nullptr;

    float s_shard[ROWS_PER_LANE];
    if (v_valid) {
        for (int r = 0; r < ROWS_PER_LANE; ++r) {
            const int k_idx = r * GDN_WARP_SIZE + lane;
            s_shard[r] = ((size_t)k_idx < kd) ? state_head[(size_t)k_idx * vd + v_idx] : 0.0f;
        }
    }

    const int total_threads = WARPS_PER_BLOCK * GDN_WARP_SIZE;
    const int tid = warp_id * GDN_WARP_SIZE + lane;

    if (seq_len > 0) {
        for (int j = tid; j < BK; j += total_threads) {
            if (j < kd) {
                q_buf[0][j] = gdn16_to_float(q_base[j]) * q_scale;
                k_buf[0][j] = gdn16_to_float(k_base[j]);
            } else {
                q_buf[0][j] = 0.0f;
                k_buf[0][j] = 0.0f;
            }
        }
        if (tid == 0) {
            scalars[0][0] = expf(gdn16_to_float(g_base[0]));
            scalars[0][1] = gdn16_to_float(beta_base[0]);
        }
        __syncthreads();
    }

    for (int t = 0; t < seq_len; ++t) {
        const int cur = t & 1;
        const int nxt = 1 - cur;
        if (t + 1 < seq_len) {
            const __half *q_next = q_base + (size_t)(t + 1) * token_stride_qk;
            const __half *k_next = k_base + (size_t)(t + 1) * token_stride_qk;
            for (int j = tid; j < BK; j += total_threads) {
                if ((size_t)j < kd) {
                    q_buf[nxt][j] = gdn16_to_float(q_next[j]) * q_scale;
                    k_buf[nxt][j] = gdn16_to_float(k_next[j]);
                } else {
                    q_buf[nxt][j] = 0.0f;
                    k_buf[nxt][j] = 0.0f;
                }
            }
            if (tid == 0) {
                scalars[nxt][0] = expf(gdn16_to_float(g_base[(size_t)(t + 1) * token_stride_g]));
                scalars[nxt][1] = gdn16_to_float(beta_base[(size_t)(t + 1) * token_stride_g]);
            }
        }

        if (v_valid) {
            const float decay = scalars[cur][0];
            const float beta_t = scalars[cur][1];
            float kv_partial = 0.0f;
            for (int r = 0; r < ROWS_PER_LANE; ++r) {
                const int k_idx = r * GDN_WARP_SIZE + lane;
                s_shard[r] *= decay;
                kv_partial = __fmaf_rn(s_shard[r], k_buf[cur][(size_t)k_idx], kv_partial);
            }
            const float kv_mem = gdn16_warp_reduce_sum(kv_partial);
            const float delta = (gdn16_to_float(v_base[(size_t)t * token_stride_v + v_idx]) - kv_mem) * beta_t;
            float y_partial = 0.0f;
            for (int r = 0; r < ROWS_PER_LANE; ++r) {
                const int k_idx = r * GDN_WARP_SIZE + lane;
                s_shard[r] = __fmaf_rn(k_buf[cur][(size_t)k_idx], delta, s_shard[r]);
                y_partial = __fmaf_rn(s_shard[r], q_buf[cur][(size_t)k_idx], y_partial);
            }
            const float y_t = gdn16_warp_reduce_sum(y_partial);
            if (lane == 0) {
                out_base[(size_t)t * token_stride_v + (size_t)v_idx] = gdn16_from_float(y_t);
            }
        }
        __syncthreads();
    }

    if (v_valid) {
        for (int r = 0; r < ROWS_PER_LANE; ++r) {
            const int k_idx = r * GDN_WARP_SIZE + lane;
            if ((size_t)k_idx < kd) {
                state_head_out[(size_t)k_idx * vd + (size_t)v_idx] = s_shard[r];
            }
        }
    }
}

// ============================================================================
// 入口(入口名/签名/槽序 = 契约,不改;快慢路由 = `gdn_rec_fast_shape`)
// ============================================================================

/// 快路形状判据 —— **必须与 `driver::gdn::recurrence_varlen_gqa_fast` 逐字同源**
/// (device 侧调不到 host fn;两边都由 `gdn_rec_geometry_matches_route` 单测钉住:
/// 一致时只是快慢,**不一致时是错的覆盖**(legacy 的 v_idx 步长 = 8,快路的 = 16))
__device__ __forceinline__ bool gdn_rec_fast_shape(size_t kd, size_t vd) {
    // **kd == 128 才走快路**（2026-12-07 实测：把 kd=256 也放进快路 —— 模板化
    // 静态索引后**与 legacy 同速**（1804~1850 vs 1804~1840 tok/s），说明 Qwen4 的
    // gdn 1.37 ms/层 不是状态寻址问题，而是**串行递推本身的并行度上限**
    // （nv·vd/C = 1024 warp，T 串行）。真提速要 FLA chunked 档（Qwen4 几何未编）。
    //
    // **2026-12-10 夜：加 `vd % (8·C) == 0`** —— 快路的状态存取已是 CTA 级合并
    // （smem 换手 + `__syncthreads`），列块必须整块覆盖；不整除时回落 legacy
    // （那里没有 barrier，近似列块安全）。driver 侧同源判据必须同步。
    return kd == 128 && (vd % (8 * OWL_GDN16_COLS_PER_WARP)) == 0;
}

extern "C" __global__ void owl_gdn_recurrence_varlen_gqa_f16(
    const __half *__restrict__ q,        // [total, NK, K]
    const __half *__restrict__ k,        // [total, NK, K]
    const __half *__restrict__ v,        // [total, NV, V]
    const __half *__restrict__ g,        // [total, NV](log 空间)
    const __half *__restrict__ beta,     // [total, NV]
    const float *__restrict__ state,     // [max_slots, NV, K, V](in;f32)
    float *__restrict__ state_out,       // 同形;out == in ⇒ 原地（旧行为）
    const float *__restrict__ slots,     // [batch](负 = 全跳)
    const float *__restrict__ cu_seqlens, // [batch + 1](f32 数值过线,契约 5)
    size_t batch, size_t nv, size_t nk,
    size_t kd, size_t vd,
    float q_scale,
    __half *__restrict__ out) {          // [total, NV, V](末参 = 输出)
    if (gdn_rec_fast_shape(kd, vd)) {
        // kd 决定模板实参（ROWS = kd/32），保持状态数组的**静态索引**
        if (kd == 128) {
            gdn_rec_cols2<4>(q, k, v, g, beta, state, state_out, slots, cu_seqlens, batch, nv,
                             nk, kd, vd, q_scale, out);
        } else {
            gdn_rec_cols2<8>(q, k, v, g, beta, state, state_out, slots, cu_seqlens, batch, nv,
                             nk, kd, vd, q_scale, out);
        }
    } else {
        gdn_rec_legacy(q, k, v, g, beta, state, state_out, slots, cu_seqlens, batch, nv, nk, kd, vd,
                       q_scale, out);
    }
}
