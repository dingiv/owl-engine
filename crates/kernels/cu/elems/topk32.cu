// ============================================================================
// **top-32 split-K 逐行候选**(2026-10-26 分布式采样用;K=32 twin)。
//
// 与 `dflash_topk.cu` 的 K=16 版**同体同算术序** —— 那份是权威实现与注释
// 出处(全序律/锦标赛/uint4 载入/平局取小索引),本文件只把常量改成 32 并
// 换名字。为什么需要 32:host 采样器的 `topk` 缺省 20 > 16;候选集必须
// **包含全局 top-k**,否则采样分布不等价。
//
// 入口契约:
//   owl_topk32_split_f16(x[vocab] f16,
//                        rep_bits/out_bits/out_counts/pen_scalars/drafts 设备指针,
//                        vocab, nparts, rows, vocab_offset, n_drafts,
//                        tmp[2*rows*nparts*K])
//   owl_topk32_merge_f16(tmp, nparts, rows, vocab, out[2*rows*K])
// 输出:值区 [rows*K) + 索引区 [rows*K, 2*rows*K)(f32 过线)。
//
// **设备端全局惩罚(2026-12-18,对照 vLLM penalties.py)**:必须在 top-K 选择
// **之前**施加 —— 被惩罚的 token 可能从第 1 名掉到第 33 名,原第 33 名必须
// 补进候选。rep_bits = prompt∪output 位图(全局 token id),out_bits/out_counts
// = output 的位图/计数;drafts[..row] = 本行之前的 spec 草稿前缀。本 rank 的
// local index 经 `vocab_offset` 映射成全局 id。三惩罚标量全中性时整段跳过
// (旧路径逐位不变);标量/表是图输入槽内容,可逐轮变而不重捕获。
// ============================================================================
#include <cuda_fp16.h>

#ifdef __CUDACC_RTC__
typedef int int32_t;
typedef unsigned short uint16_t;
typedef long long int64_t;
typedef unsigned long long uint64_t;
#endif

#define TOPK32_BLOCK 256
#define TOPK32_K 32
#define TOPK32_NWARP (TOPK32_BLOCK / 32)
#define TOPK32_HIST 256

// ---------------------------------------------------------------------------
// 2b) split-K 逐行 top-K(K=16 烘焙)—— **段一**(2026-10-14 D2 性能战线)
//
// 动机:上面 `owl_topk16_f16` 的 grid=(rows,1,1) 结构性问题 —— rows = DEPTH = 7
// ⇒ 只用 7/132 SM;实测(CUPTI 图内逐核)1067.9 µs/次,而 **纯扫描地板仅 16.5 µs**
// (3.48 MB @ 224 GB/s)。三段分解定谳(详见 crates/kernels/tests/topk16_probe.rs):
//   ① **旧插入法动态索引** ⇒ ptxas 落 128 B 栈帧(局部内存),比寄存器展开慢 6.7×;
//   ② **每线程 1 个在飞载入** ⇒ 970 元素/线程全被访存延迟串死(纯扫描地板同结构
//      却快 100×:小循环体能被 ptxas 软件流水);
//   ③ **16 轮 smem argmax 归并 = 144 次 __syncthreads ≈ 20 µs/块**(同步墙)。
// 对策 = `rows×nparts` 网格(每块只扫 vocab/nparts)+ uint4 向量载入 +
//       寄存器全展开插入 + **warp shuffle 锦标赛**(零 syncthreads)。
//
// 全序律(必须):插入按 **(值降, 索引升) 严格全序**。只比值会让同值不同索引
// 乱序 ⇒ 锦标赛"winner 恒在持方 lane 的 slot 0"前提破裂 ⇒ 同值被重复选中
// (实测 112 槽中差 1)。平局取小索引,与 owl_argmax / torch.topk(sorted) 同律。
//
// 输出单缓冲(`tmp`;解释器单输出槽约定):
//   tmp[0, N)          值区   f32, N = rows*nparts*K,行主 [row*nparts+part]*K + k
//   tmp[N, 2N)         索引区 **int32 位型**(零转换;契约 5 的 f32 化在段二做)
// ---------------------------------------------------------------------------
#define TOPK32_NWARP (TOPK32_BLOCK / 32)

/// (值降, 索引升)严格全序比较:真 = (v,iv) 优于 (w,iw)
__device__ __forceinline__ bool topk32_gt(float v, int iv, float w, int iw) {
    return (v > w) || (v == w && iv < iw);
}

/// 位集命中(全局 token id 索引;`bits` 为 u32 打包的 little-endian 位图)。
__device__ __forceinline__ bool topk32_bit_has(
    const unsigned int* __restrict__ bits, unsigned int gid) {
    return ((bits[gid >> 5] >> (gid & 31u)) & 1u) != 0u;
}

/// **vLLM 同语义全局惩罚**(2026-12-18):repetition 吃 prompt ∪ output ∪ 本轮
/// draft 前缀;presence/frequency 只吃 output ∪ draft 前缀。每个 token 在扫描
/// logits 时只遇到一次 ⇒ repetition 天然"每个 distinct token 只罚一次"。
/// 语义:
/// - `rep_bits`  = prompt ∪ output 的 presence 位图(rep != 1 时有效)
/// - `out_counts`= output 逐 token 计数(仅 frequency != 0 时被读)
/// - `out_bits`  = output presence 位图(frequency == 0 且 presence != 0 时被读)
/// - 余下 `drafts[0..nd]` = 本行之前的 speculative 草稿前缀(行 0 为空)
__device__ __forceinline__ float topk32_penalize(
    float v,
    unsigned int gid,
    const unsigned int* __restrict__ rep_bits,
    const unsigned int* __restrict__ out_bits,
    const unsigned int* __restrict__ out_counts,
    const unsigned int* __restrict__ drafts,
    int nd,
    float rep,
    float pres,
    float freq) {
    const bool use_rep = rep != 1.0f;
    const bool use_freq = freq != 0.0f;
    bool in_rep = use_rep ? topk32_bit_has(rep_bits, gid) : false;
    unsigned int cnt = 0u;
    bool seen = false;
    if (use_freq) {
        cnt = out_counts[gid];
        seen = cnt > 0u;
    } else if (pres != 0.0f) {
        seen = topk32_bit_has(out_bits, gid);
    }
    for (int j = 0; j < nd; ++j) {
        if (drafts[j] == gid) {
            if (use_rep) in_rep = true;
            seen = true;
            if (use_freq) cnt += 1u;
        }
    }
    if (in_rep) v = (v > 0.0f) ? v / rep : v * rep;
    if (seen) {
        const float c = use_freq ? (float)cnt : 0.0f;
        v -= pres + freq * c;
    }
    return v;
}

/// 寄存器 top-16 插入(全展开常量索引;tk_tour 的"winner 在 slot 0"前提靠它)
__device__ __forceinline__ void topk32_push(float v, int ii, float* tv, int* ti) {
    if (topk32_gt(v, ii, tv[TOPK32_K - 1], ti[TOPK32_K - 1])) {
        #pragma unroll
        for (int k = 0; k < TOPK32_K; ++k) {
            if (topk32_gt(v, ii, tv[k], ti[k])) {
                const float t = tv[k];
                const int t2 = ti[k];
                tv[k] = v; ti[k] = ii; v = t; ii = t2;
            }
        }
    }
}

/// warp 内 16 轮锦标赛:第 k 名由 lane k 写入 out_v/out_i(**零 syncthreads**;
/// 全序律保证持方 winner 恒在 slot 0 ⇒ 弹出只需左移)
__device__ __forceinline__ void topk32_tour(float* tv, int* ti, int lane, int sid,
                                              float* out_v, int* out_i) {
    #pragma unroll 1
    for (int k = 0; k < TOPK32_K; ++k) {
        float bv = tv[0];
        int bi = ti[0];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            const int   oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (topk32_gt(ov, oi, bv, bi)) { bv = ov; bi = oi; }
        }
        if (lane == k) { out_v[k] = bv; out_i[k] = bi; }
        if (ti[0] == bi) {   // 本 lane 持 winner(索引唯一;哨兵可多 lane 同持)
            #pragma unroll
            for (int j = 0; j < TOPK32_K - 1; ++j) { tv[j] = tv[j + 1]; ti[j] = ti[j + 1]; }
            tv[TOPK32_K - 1] = -3.4e38f; ti[TOPK32_K - 1] = sid;
        }
    }
}

extern "C" __global__ void owl_topk32_split_f16(
    const __half* __restrict__ x,            // [rows, vocab](本 rank 半表)
    const unsigned int* __restrict__ rep_bits,   // [ceil(vocab_total/32)] prompt∪output 位图
    const unsigned int* __restrict__ out_bits,   // [ceil(vocab_total/32)] output 位图(presence 用)
    const unsigned int* __restrict__ out_counts, // [vocab_total] output 计数(frequency 用)
    const float* __restrict__ pen_scalars,   // [3] = [rep, presence, frequency]
    const unsigned int* __restrict__ drafts, // [n_drafts] 本轮草稿前缀(全局 id)
    int vocab,
    int nparts,
    int rows,
    int vocab_offset,
    int n_drafts,
    float* __restrict__ tmp) {               // [2*rows*nparts*K]:值区 + 索引区
    const int row  = blockIdx.x / nparts;
    const int part = blockIdx.x % nparts;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int chunk = (vocab + nparts - 1) / nparts;
    const int lo = part * chunk;
    const int hi = min(vocab, lo + chunk);
    const int n = hi > lo ? (hi - lo) : 0;   // nparts > vocab 时尾部空段(测试小词表)
    const __half* base = x + (unsigned long long)row * vocab + (lo < vocab ? lo : vocab);

    // 全局惩罚标量(每 block 统一分支):全中性时整段跳过,旧路径逐位不变。
    const float pen_rep = pen_scalars[0];
    const float pen_pres = pen_scalars[1];
    const float pen_freq = pen_scalars[2];
    const bool penalize = (pen_rep != 1.0f) || (pen_pres != 0.0f) || (pen_freq != 0.0f);
    const int nd = n_drafts > 0 ? min(row, n_drafts) : 0;

    float tv[TOPK32_K];
    int   ti[TOPK32_K];
    #pragma unroll
    for (int k = 0; k < TOPK32_K; ++k) { tv[k] = -3.4e38f; ti[k] = vocab; }

    // 向量段:uint4 = 8 half/线程/迭代(16B 对齐时;否则全程标量兜底)
    const int nvec = (((unsigned long long)base & 15ull) == 0ull) ? (n >> 3) : 0;
    const uint4* vb = (const uint4*)base;
    #pragma unroll 1
    for (int v = tid; v < nvec; v += TOPK32_BLOCK) {
        const uint4 u = vb[v];
        const int i0 = lo + v * 8;
        float f[8];
        f[0] = __half2float(__ushort_as_half((unsigned short)(u.x & 0xffffu)));
        f[1] = __half2float(__ushort_as_half((unsigned short)(u.x >> 16)));
        f[2] = __half2float(__ushort_as_half((unsigned short)(u.y & 0xffffu)));
        f[3] = __half2float(__ushort_as_half((unsigned short)(u.y >> 16)));
        f[4] = __half2float(__ushort_as_half((unsigned short)(u.z & 0xffffu)));
        f[5] = __half2float(__ushort_as_half((unsigned short)(u.z >> 16)));
        f[6] = __half2float(__ushort_as_half((unsigned short)(u.w & 0xffffu)));
        f[7] = __half2float(__ushort_as_half((unsigned short)(u.w >> 16)));
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int ii = i0 + j;
            float v = f[j];
            if (penalize)
                v = topk32_penalize(
                    v, (unsigned int)(vocab_offset + ii),
                    rep_bits, out_bits, out_counts, drafts, nd,
                    pen_rep, pen_pres, pen_freq);
            topk32_push(v, ii, tv, ti);
        }
    }
    // 标量尾(含未对齐兜底)
    for (int i = lo + nvec * 8 + tid; i < hi; i += TOPK32_BLOCK) {
        float v = __half2float(base[i - lo]);
        if (penalize)
            v = topk32_penalize(
                v, (unsigned int)(vocab_offset + i),
                rep_bits, out_bits, out_counts, drafts, nd,
                pen_rep, pen_pres, pen_freq);
        topk32_push(v, i, tv, ti);
    }

    // 块内归并:各 warp 锦标赛 → smem 候选 → warp0 再锦标赛 → 直写 tmp
    // (块内跨 warp 只 1 次同步;旧 16 轮 smem argmax 是 144 次)
    __shared__ float sw[TOPK32_NWARP * TOPK32_K];
    __shared__ int   swi[TOPK32_NWARP * TOPK32_K];
    const int warp = tid >> 5;
    topk32_tour(tv, ti, lane, vocab, sw + warp * TOPK32_K, swi + warp * TOPK32_K);
    __syncthreads();
    if (warp == 0) {
        #pragma unroll
        for (int k = 0; k < TOPK32_K; ++k) { tv[k] = -3.4e38f; ti[k] = vocab; }
        for (int i = lane; i < TOPK32_NWARP * TOPK32_K; i += 32)
            topk32_push(sw[i], swi[i], tv, ti);
        const long long bv = (long long)(row * nparts + part) * TOPK32_K;
        const long long bi = (long long)rows * nparts * TOPK32_K + bv;
        topk32_tour(tv, ti, lane, vocab, tmp + bv, (int*)(tmp + bi));
    }
}

// ---------------------------------------------------------------------------
// 2c) split-K 段二:**一行一 warp**(block=32),把 nparts×16 候选归并成 top-16
//      —— 零 __syncthreads(warp 内 shuffle 锦标赛)。grid = rows。
// 契约与 2) 同:输出 [2*rows*K](值区行主 + 索引区,索引 **f32**,供 SliceView
// 行内对齐切分);平局取小索引。
// ---------------------------------------------------------------------------
extern "C" __global__ void owl_topk32_merge_f16(
    const float* __restrict__ tmp,  // 段一输出 [2*rows*nparts*K]
    int nparts,
    int rows,
    int vocab,
    float* __restrict__ out) {      // [2*rows*K]
    const int row = blockIdx.x;
    const int lane = threadIdx.x;
    const int n = nparts * TOPK32_K;
    const float* pvs = tmp + (long long)row * n;
    const int*   pis = (const int*)(tmp + (long long)rows * n + (long long)row * n);

    float tv[TOPK32_K];
    int   ti[TOPK32_K];
    #pragma unroll
    for (int k = 0; k < TOPK32_K; ++k) { tv[k] = -3.4e38f; ti[k] = vocab; }
    for (int i = lane; i < n; i += 32) topk32_push(pvs[i], pis[i], tv, ti);

    // 值区直写(out 值半区本就是 f32);索引经 smem 转 f32(契约 5)
    __shared__ int sidx[TOPK32_K];
    topk32_tour(tv, ti, lane, vocab, out + row * TOPK32_K, sidx);
    __syncwarp();
    if (lane < TOPK32_K)
        out[rows * TOPK32_K + row * TOPK32_K + lane] = (float)sidx[lane];
}
