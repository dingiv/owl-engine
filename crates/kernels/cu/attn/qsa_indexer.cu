// ============================================================================
// Qwen4 QSA indexer（2026-12-04，GPU 验收核）
//
// 语义锚 = `crates/models/src/qwen4/qsa_ref.rs`:
//   compress_group_keys + index_scores + select_from_scores
//
// 两个入口 × 两种输入 dtype（同一 device body）：
//   owl_qsa_compress_groups_{f16,f32}  raw K [T,D] → group mean →
//        zero-centered RMSNorm(1+w) → group 首 token partial RoPE
//        → group_keys [G,D] f32
//   owl_qsa_indexer_select_{f16,f32}   q [T,Hq,D] + group_keys [G,D] f32
//        → scores/relu/sqrt(D) → stable top-k groups → 展开 token
//        → selection [T,W] i32 + valid [T]
//
// **f32 是验收/真值档**（HF 的 linear/norm 输出就是 f32；f16 化会丢
// 1e-3 并可能翻 top-k）。f16 档给生产 F16 执行域用，输入先上采到 f32
// 再算，group_keys/selection 仍是 f32/i32。
//
// **首版是正确性优先**：top-k 用单线程 O(k·G) 扫描，G 受 dynamic shared
// 上限约束（本 fixture G=8；真机 512 group 也远低于上限）。长上下文
// （G ≫ 1024）需要 radix/bitonic top-k，留给生产核。
//
// 布局与 -1 契约同 sparse attention：selection 行 =
// [budget 个 group token 槽][compress-1 个 tail 槽]，-1 可出现在任意槽。
// ============================================================================
#include <cuda_fp16.h>
#if defined(__CUDACC_RTC__)
typedef unsigned int uint32_t;
#else
#include <cstdint>
#endif

#define QSA_MAX_D 256
#define QSA_NEG_INF (-3.0e38f)

__device__ __forceinline__ float qsa_to_float(float x) { return x; }
__device__ __forceinline__ float qsa_to_float(__half x) { return __half2float(x); }

// 2026-12-12：top-k 的**精确基数阈值**。把 float 映射成保序 u32
// （负数是 ~bits，正数是 bits|sign），于是“按 score 降序”=“按 key 降序”，
// 同分仍按 group index 升序由第二关键字（g）裁决。
__device__ __forceinline__ unsigned qsa_order_key(float s) {
    const float v = s + 0.0f;
    if (!(v == v)) return 0u;
    const unsigned b = __float_as_uint(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

// 2026-12-12：f16×f16 → f32 的 m16n8k16 MMA。indexer 的 q/k 本来就是 f16；
// f16 乘积在 f32 里精确，tensor core 只改变**求和次序**（不是数值精度）。
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
#define QSA_IDX_TC 1
#else
#define QSA_IDX_TC 0
#endif
__device__ __forceinline__ void qsa_mma_f16(float* c, const uint32_t* a, const uint32_t* b) {
#if QSA_IDX_TC
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#else
    (void)c; (void)a; (void)b;
    __trap();
#endif
}

// 块内 exclusive scan（v 个元素，最多 1024 线程）。返回值 = 本线程之前的和。
__device__ __forceinline__ int qsa_block_excl_scan(int v, int* s_warp) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    int x = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) s_warp[warp] = x;
    __syncthreads();
    if (warp == 0) {
        const int w = s_warp[lane];
        int z = w;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, z, o);
            if (lane >= o) z += y;
        }
        s_warp[lane] = z - w;
        if (lane == 31) s_warp[32] = z;
    }
    __syncthreads();
    const int r = s_warp[warp] + x - v;
    __syncthreads();
    return r;
}

template <typename Elem>
__device__ __forceinline__ void qsa_compress_groups_body(
    const Elem* __restrict__ k,    // [T, D] raw（未 k_layernorm）
    const Elem* __restrict__ w,    // [D] k_layernorm.weight（zero-centered）
    const Elem* __restrict__ cos,  // [T, R]
    const Elem* __restrict__ sin,  // [T, R]
    int T, int D, int R, int cos_stride, int G, float eps,
    float* __restrict__ group_keys) { // [G, D]
    if (D > QSA_MAX_D || blockDim.x != (unsigned)D || R > D || (R & 1)) {
        __trap();
    }
    const int g = blockIdx.x;
    const int d = threadIdx.x;
    __shared__ float s[QSA_MAX_D];

    // 4-token group mean（raw K）
    float sum = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        sum += qsa_to_float(k[(long long)(g * 4 + j) * D + d]);
    }
    const float mean = sum * 0.25f;

    // zero-centered RMSNorm: x * rsqrt(mean(x²)+eps) * (1+w)
    s[d] = mean * mean;
    __syncthreads();
    for (int step = D / 2; step > 0; step >>= 1) {
        if (d < step) {
            s[d] += s[d + step];
        }
        __syncthreads();
    }
    // 同 qsa_prepare.cu：先取归约结果进寄存器并加屏障，避免写 s[d] 与读 s[0] 竞态。
    const float s0 = s[0];
    __syncthreads();
    const float inv = rsqrtf(s0 / (float)D + eps);
    const float x = mean * inv * (1.0f + qsa_to_float(w[d]));
    s[d] = x;
    __syncthreads();

    // group 首 token 的 partial RoPE（NeoX 半旋转）
    const int first = g * 4;
    if (d < R / 2) {
        const float x1 = s[d];
        const float x2 = s[d + R / 2];
        const float c = qsa_to_float(cos[first * cos_stride + d]);
        const float sn = qsa_to_float(sin[first * cos_stride + d]);
        group_keys[(long long)g * D + d] = x1 * c - x2 * sn;
        group_keys[(long long)g * D + d + R / 2] = x2 * c + x1 * sn;
    } else if (d >= R) {
        group_keys[(long long)g * D + d] = s[d];
    }
}

template <typename Elem>
__device__ __forceinline__ void qsa_indexer_select_body(
    const Elem* __restrict__ q,            // [T, Hq, D]（已 q_layernorm+RoPE）
    const float* __restrict__ group_keys,  // [G, D]
    int T, int G, int Hq, int D, int budget, int compress, int W,
    int* __restrict__ selection,           // [T, W]
    int* __restrict__ valid) {             // [T]
    if (D > QSA_MAX_D || blockDim.x != (unsigned)D) {
        __trap();
    }
    const int t = blockIdx.x;
    const int d = threadIdx.x;
    const int visible = (t + 1) / compress;
    const int gb = budget / compress;
    const float scale = rsqrtf((float)D);

    extern __shared__ float sh[];
    float* scores = sh;                  // [G]
    int* used = (int*)(scores + G);      // [G]
    float* red = (float*)(used + G);     // [D]
    int* sel = (int*)(red + D);          // [gb]

    if (d == 0) {
        for (int g = 0; g < G; ++g) {
            scores[g] = QSA_NEG_INF;
            used[g] = 0;
        }
    }
    __syncthreads();

    for (int g = 0; g < visible; ++g) {
        float acc = 0.0f;
        for (int h = 0; h < Hq; ++h) {
            red[d] = qsa_to_float(q[((long long)t * Hq + h) * D + d]) *
                     group_keys[(long long)g * D + d];
            __syncthreads();
            for (int step = D / 2; step > 0; step >>= 1) {
                if (d < step) {
                    red[d] += red[d + step];
                }
                __syncthreads();
            }
            if (d == 0) {
                acc += fmaxf(red[0], 0.0f);
            }
            // 防止下一 head 的 red 写覆盖 thread 0 正在读的 red[0]
            __syncthreads();
        }
        if (d == 0) {
            scores[g] = acc * scale;
        }
        __syncthreads();
    }

    // 稳定 top-k：分数降序，同分 group index 升序
    if (d == 0) {
        for (int s = 0; s < gb; ++s) {
            int best = -1;
            float bestv = QSA_NEG_INF;
            for (int g = 0; g < visible; ++g) {
                if (used[g]) {
                    continue;
                }
                if (scores[g] > bestv ||
                    (scores[g] == bestv && (best < 0 || g < best))) {
                    bestv = scores[g];
                    best = g;
                }
            }
            sel[s] = best;
            if (best >= 0) {
                used[best] = 1;
            }
        }

        int pos = 0;
        for (int s = 0; s < gb; ++s) {
            const int g = sel[s];
            for (int j = 0; j < compress; ++j) {
                if (g < 0) {
                    selection[t * W + pos++] = -1;
                } else {
                    const int idx = g * compress + j;
                    selection[t * W + pos++] = (idx <= t) ? idx : -1;
                }
            }
        }
        // **行内紧凑**（2026-12-08）：tail（末组 compress-1 个 token）放在有效
        // 前缀之后、-1 之前 —— 旧式把 tail 放在行尾、中间一大段 -1，导致
        // attention 的「按 valid 提前退出」要扫完全部 -1 才见到 tail（实测
        // 191.7 µs 与不早退相同）。布局仍是「有效项在前」。
        const int complete = (t + 1) / compress;
        for (int j = 0; j < compress - 1 && pos < W; ++j) {
            const int idx = complete * compress + j;
            selection[t * W + pos++] = (idx <= t) ? idx : -1;
        }
        while (pos < W) {
            selection[t * W + pos++] = -1;
        }
        int nv = 0;
        for (int i = 0; i < W; ++i) {
            if (selection[t * W + i] >= 0) {
                ++nv;
            }
        }
        valid[t] = nv;
    }
}

extern "C" __global__ void owl_qsa_compress_groups_f16(
    const __half* __restrict__ k, const __half* __restrict__ w,
    const __half* __restrict__ cos, const __half* __restrict__ sin,
    int T, int D, int R, int cos_stride, int G, float eps,
    float* __restrict__ group_keys) {
    qsa_compress_groups_body<__half>(k, w, cos, sin, T, D, R, cos_stride, G, eps,
                                     group_keys);
}

extern "C" __global__ void owl_qsa_compress_groups_f32(
    const float* __restrict__ k, const float* __restrict__ w,
    const float* __restrict__ cos, const float* __restrict__ sin,
    int T, int D, int R, int cos_stride, int G, float eps,
    float* __restrict__ group_keys) {
    qsa_compress_groups_body<float>(k, w, cos, sin, T, D, R, cos_stride, G, eps,
                                    group_keys);
}

extern "C" __global__ void owl_qsa_indexer_select_f16(
    const __half* __restrict__ q, const float* __restrict__ group_keys,
    int T, int G, int Hq, int D, int budget, int compress, int W, int eps_unused,
    int* __restrict__ selection, int* __restrict__ valid) {
    qsa_indexer_select_body<__half>(q, group_keys, T, G, Hq, D, budget, compress, W,
                                    selection, valid);
}

extern "C" __global__ void owl_qsa_indexer_select_f32(
    const float* __restrict__ q, const float* __restrict__ group_keys,
    int T, int G, int Hq, int D, int budget, int compress, int W, int eps_unused,
    int* __restrict__ selection, int* __restrict__ valid) {
    qsa_indexer_select_body<float>(q, group_keys, T, G, Hq, D, budget, compress, W,
                                   selection, valid);
}

// ============================================================================
// paged select：compressed cache 走主 KV 的 block table
//
//   k_cache   [blocks, states, 1, D]   states = page_tokens / compress
//   block_table[requests, max_pages]   物理块号（-1 = 无效）
//   token_to_req [T] / visible [T] / logical_pos [T]  = D1 metadata
//
// 逻辑 group g → page = g/states，row = g%states，
//               phys = block_table[req, page]，
//               key = k_cache[(phys*states + row)*D + d]
// 其余 top-k/展开/tail 语义与连续版逐字一致；tail 用 logical_pos。
// ============================================================================

/// 越界页号计数（页号上界门；首个现场走 printf，其余只计数）
__device__ unsigned g_qsa_idx_phys_bad = 0;

template <typename Elem>
__device__ __forceinline__ void qsa_indexer_select_paged_body(
    const Elem* __restrict__ q,               // [T, Hq, D]
    const Elem* __restrict__ k_cache,         // [blocks, states, 1, D]
    const int* __restrict__ block_table,      // [requests, max_pages]
    const int* __restrict__ token_to_req,     // [T]
    const int* __restrict__ visible,          // [T]
    const int* __restrict__ logical_pos,      // [T]
    int T, int G_max, int Hq, int D, int budget, int compress, int W,
    int states, int max_pages,
    int* __restrict__ selection,              // [T, W]
    int* __restrict__ valid) {                // [T]
    if (D > QSA_MAX_D || blockDim.x < 32 || blockDim.x > 1024 || (blockDim.x & 31) != 0) {
        __trap();
    }
    const int t = blockIdx.x;
    const int d = threadIdx.x;
    const int vis = min(visible[t], G_max);
    const int gb = budget / compress;
    const float scale = rsqrtf((float)D);
    const int req = token_to_req[t];

    extern __shared__ float sh[];
    float* scores = sh;                  // [G_max]
    int* used = (int*)(scores + G_max);  // [G_max]（top-k 候选槽）
    float* red = (float*)(used + G_max); // [D]（旧树归约遗留，现不用）
    int* sel = (int*)(red + D);          // [gb]

    // 2026-12-12：Q 一次搬入 smem；生产几何（Hq=4/D=128）走 **f16 tensor core**
    // 块打分，其余几何保留原 f32 warp-dot 路径。TC 的 f16 乘积在 f32 里精确，
    // 只改变求和次序；`qsa_indexer_big_compare` 的 small/big/split 逐位门把守。
    const int lane = d & 31;
    const int warp = d >> 5;
    const int nwarp = (int)(blockDim.x >> 5);

    auto group_row = [&](int g) -> long long {
        const int page = g / states;
        const int row = g % states;
        const int phys = (req >= 0 && page < max_pages)
                             ? block_table[req * max_pages + page]
                             : -1;
        // **页号上界门**（2026-12-16 越界案）：块表里的页号是**设备数据**，
        // 只有 <0 门时一个坏值就直接变成 `phys*states*D` 的全局偏移 ——
        // 实测形态 = `FAULT_PDE ACCESS_TYPE_VIRT_READ`（地址越出所有活块）。
        // 合法不变量：物理页号 ∈ [0, max_pages)（表按池宽补齐）。越界就跳过，
        // 并把**首个现场**打出来（不静默）。
        if (phys >= max_pages) {
            if (d == 0 && atomicAdd(&g_qsa_idx_phys_bad, 1u) < 8u) {
                printf("[qsa-indexer] 块表页号越界 phys=%d max_pages=%d req=%d page=%d T=%d\n",
                       phys, max_pages, req, page, T);
            }
            return -1;
        }
        return (phys >= 0) ? ((long long)phys * states + row) : -1;
    };

    auto scalar_scores = [&]() {
        float* q_s = (float*)(sel + gb);  // [Hq*D]
        for (int i = d; i < Hq * D; i += (int)blockDim.x) {
            q_s[i] = qsa_to_float(q[(long long)t * Hq * D + i]);
        }
        __syncthreads();
        for (int g = warp; g < vis; g += nwarp) {
            const long long base = group_row(g);
            if (base < 0) {
                if (lane == 0) scores[g] = QSA_NEG_INF;
                continue;
            }
            float kreg[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int dd = lane + 32 * i;
                kreg[i] = (dd < D) ? qsa_to_float(k_cache[base * D + dd]) : 0.0f;
            }
            float acc = 0.0f;
            for (int h = 0; h < Hq; ++h) {
                const float* qh = q_s + h * D;
                float dot = 0.0f;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int dd = lane + 32 * i;
                    if (dd >= D) break;
                    dot = fmaf(qh[dd], kreg[i], dot);
                }
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    dot += __shfl_down_sync(0xffffffffu, dot, off);
                }
                dot = __shfl_sync(0xffffffffu, dot, 0);
                acc += fmaxf(dot, 0.0f);
            }
            if (lane == 0) scores[g] = acc * scale;
        }
    };

    if constexpr (QSA_IDX_TC && sizeof(Elem) == 2) {
        if (Hq == 4 && D == 128) {
            // ---- f16 MMA：CTA=1 query；16 warp 各吃 8-group n-tile ----
            __half* q_h = (__half*)(sel + gb);  // [4*128]
            for (int i = d; i < Hq * D; i += (int)blockDim.x) {
                q_h[i] = q[(long long)t * Hq * D + i];
            }
            __syncthreads();
            const int gid = lane >> 2;   // 0..7：K 的 8 个 block 列 / C 的行组
            const int t4 = lane & 3;
            uint32_t qa0[8], qa2[8];
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                qa0[ks] = 0;
                qa2[ks] = 0;
            }
            if (gid < 4) {
                const __half* qr = q_h + gid * D;
#pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    qa0[ks] = *reinterpret_cast<const uint32_t*>(qr + ks * 16 + 2 * t4);
                    qa2[ks] = *reinterpret_cast<const uint32_t*>(qr + ks * 16 + 8 + 2 * t4);
                }
            }
            const int n_tiles = (vis + 7) / 8;
            for (int nt = warp; nt < n_tiles; nt += nwarp) {
                const int gbase = nt * 8;
                const int glane = gbase + gid;
                const long long row = (glane < vis) ? group_row(glane) : -1;
                const __half* kb = (row >= 0) ? (reinterpret_cast<const __half*>(k_cache) + row * D)
                                              : nullptr;
                float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    uint32_t b[2] = {0u, 0u};
                    if (kb) {
                        b[0] = *reinterpret_cast<const uint32_t*>(kb + ks * 16 + 2 * t4);
                        b[1] = *reinterpret_cast<const uint32_t*>(kb + ks * 16 + 8 + 2 * t4);
                    }
                    const uint32_t a[4] = {qa0[ks], 0u, qa2[ks], 0u};
                    qsa_mma_f16(c, a, b);
                }
                float v0 = fmaxf(c[0], 0.0f);
                float v1 = fmaxf(c[1], 0.0f);
#pragma unroll
                for (int off = 4; off <= 8; off <<= 1) {
                    v0 += __shfl_xor_sync(0xffffffffu, v0, off);
                    v1 += __shfl_xor_sync(0xffffffffu, v1, off);
                }
                if (gid == 0) {
                    const int g0 = gbase + 2 * t4;
                    const int g1 = g0 + 1;
                    scores[g0] = (g0 < vis && group_row(g0) >= 0) ? v0 * scale : QSA_NEG_INF;
                    scores[g1] = (g1 < vis && group_row(g1) >= 0) ? v1 * scale : QSA_NEG_INF;
                }
            }
        } else {
            scalar_scores();
        }
    } else {
        scalar_scores();
    }
    __syncthreads();  // scores[] 交给 top-k（thread 0）

    // ── top-k：**精确基数阈值 + 候选集内名次**（2026-12-12，Strata 思路）──
    //
    // 旧形态 O(vis²/blockDim) 的并行名次在 8k（vis=2048）仍是 indexer 的
    // 主成本：每查询每线程扫 2048 个分数。这里改用 Strata 的 radix select：
    //   ① 4 趟 8-bit 直方图找“第 gb 大的 key”阈值（O(4·vis)）；
    //   ② 只把 key > thr（以及恰好等于 thr 的前 eq_budget 个，按 g 升序）
    //      收进候选数组，ncand == gb；
    //   ③ 候选数组内仍按原全序 (score 降序, g 升序) 算 rank，写 sel[rank]。
    // 这样选择集合、选择顺序、展开顺序都与旧核**逐位一致**，只是把
    // O(vis²) 降到 O(4·vis + gb²/blockDim)。`used` 数组此时只作候选槽。
    const int gb_eff = (gb < vis) ? gb : vis;
    int* cand = used;
    __shared__ int s_hist[256];
    __shared__ int s_scan[33];
    __shared__ int s_digit, s_above, s_ncand;
    for (int s = d; s < gb; s += (int)blockDim.x) {
        sel[s] = -1;
    }
    __syncthreads();
    if (vis <= gb) {
        for (int g = d; g < vis; g += (int)blockDim.x) {
            cand[g] = g;
        }
        if (d == 0) s_ncand = vis;
        __syncthreads();
    } else {
        unsigned prefix = 0u;
        int above = 0;
        for (int shift = 24; shift >= 0; shift -= 8) {
            for (int i = d; i < 256; i += (int)blockDim.x) s_hist[i] = 0;
            __syncthreads();
            const unsigned hi_mask = (shift == 24) ? 0u : (0xffffffffu << (shift + 8));
            for (int g = d; g < vis; g += (int)blockDim.x) {
                const unsigned k = qsa_order_key(scores[g]);
                if ((k & hi_mask) == (prefix & hi_mask)) {
                    atomicAdd(&s_hist[(k >> shift) & 255u], 1);
                }
            }
            __syncthreads();
            if (d == 0) {
                int cum = above;
                int digit = 255;
                for (; digit > 0; --digit) {
                    if (cum + s_hist[digit] >= gb) break;
                    cum += s_hist[digit];
                }
                s_digit = digit;
                s_above = cum;
            }
            __syncthreads();
            prefix |= (unsigned)s_digit << shift;
            above = s_above;
            __syncthreads();
        }
        const unsigned thr = prefix;
        const int eq_budget = gb - above;
        // 等值 tie 按 g 升序取前 eq_budget 个：连续区间 + 块内前缀和。
        const int per = (vis + (int)blockDim.x - 1) / (int)blockDim.x;
        const int b0 = d * per;
        const int b1 = (b0 + per < vis) ? b0 + per : vis;
        int eq_local = 0;
        for (int g = b0; g < b1; ++g) {
            if (qsa_order_key(scores[g]) == thr) ++eq_local;
        }
        for (int i = d; i < 33; i += (int)blockDim.x) s_scan[i] = 0;
        __syncthreads();
        const int eq_before = qsa_block_excl_scan(eq_local, s_scan);
        if (d == 0) s_ncand = 0;
        __syncthreads();
        int eq_seen = 0;
        for (int g = b0; g < b1; ++g) {
            const unsigned k = qsa_order_key(scores[g]);
            bool take = (k > thr);
            if (k == thr) {
                if (eq_before + eq_seen < eq_budget) take = true;
                ++eq_seen;
            }
            if (take) {
                const int pos = atomicAdd(&s_ncand, 1);
                cand[pos] = g;
            }
        }
        __syncthreads();
    }
    for (int i = d; i < s_ncand; i += (int)blockDim.x) {
        const int g = cand[i];
        const float sv = scores[g];
        int rank = 0;
        for (int j = 0; j < s_ncand; ++j) {
            const int g2 = cand[j];
            const float s2 = scores[g2];
            if (s2 > sv || (s2 == sv && g2 < g)) ++rank;
        }
        sel[rank] = g;
    }
    __syncthreads();
    // **并行展开**（2026-12-08 ncu 定谳）：旧形是 `if (d == 0)` 单线程串行写 W 个槽
    // （W = 2051；实测该核 Compute 0.22% / Issue 0.10% / grid=1 ⇒ **99.8% 空转**）。
    // 展开的下标是**稠密**的（`sel[0..gb_eff)` 无 -1，只有尾段才是 -1）⇒
    // `out_pos = s·compress + j` 可直接反解，逐槽独立 ⇒ 与串行**同值同位**。
    {
        const int pos = logical_pos[t];
        const int tail = compress - 1;
        const int fill_to = (W > tail) ? (W - tail) : 0;
        const int dense = min(gb_eff * compress, fill_to);
        for (int i = d; i < dense; i += (int)blockDim.x) {
            const int s = i / compress;
            const int j = i - s * compress;
            const int g = sel[s];
            if (g < 0) {
                selection[t * W + i] = -1;
            } else {
                const int idx = g * compress + j;
                selection[t * W + i] = (idx <= pos) ? idx : -1;
            }
        }
        // **行内紧凑**（同旧形）：tail 紧跟有效前缀（≤ compress-1 个 ⇒ 单线程即可）
        //
        // **写覆盖律（A1 修复，2026-12-15）**：tail 段的末端是**块内全线程同一值**
        // `o_end`，填 -1 从 `o_end + d` 起步 ⇒ 块内 **恰好覆盖** `[o_end, W)`：
        //   · 旧形（`for (i = o; i < W; i += blockDim)`，`o` 是**每线程**寄存器）
        //     ⇒ 每个线程都从 `dense` 起步：`[dense+1, dense+blockDim)` 除一个
        //     1023 步长的稀疏点外**无人写**（A1 实测 W=515 时 `[4,515)` 全漏，
        //     漏写槽读上一任池字节 ⇒ 同一 prompt 跨 turn 漂）；
        //   · `d == 0 ? o : o` 这种"看似分支实则同值"也挡不住 —— 必须靠 `+ d`
        //     把所有线程错开，且 tail 槽由 thread 0 独占（否则 tail 被 -1 覆写）。
        const int complete = (pos + 1) / compress;
        const int tail_n = min(compress - 1, W - dense);
        const int o_end = dense + tail_n;
        if (d == 0) {
            for (int j = 0; j < tail_n; ++j) {
                const int idx = complete * compress + j;
                selection[t * W + dense + j] = (idx <= pos) ? idx : -1;
            }
        }
        __syncthreads();
        for (int i = o_end + d; i < W; i += (int)blockDim.x) {
            selection[t * W + i] = -1;
        }
        __syncthreads();
        // 有效计数：块内并行归约（同旧形的"非负计数"）—— 读全局行 ⇒ 需屏障
        int nv = 0;
        for (int i = d; i < W; i += (int)blockDim.x) {
            nv += (selection[t * W + i] >= 0) ? 1 : 0;
        }
        __shared__ int nv_sh;
        if (d == 0) nv_sh = 0;
        __syncthreads();
        atomicAdd(&nv_sh, nv);
        __syncthreads();
        if (d == 0) valid[t] = nv_sh;
    }
}



// ============================================================================
// **8k–16k paged select：W 维 split + 全局 scores/rank**（2026-12-10）
//
// 动机：小核 `grid=(T,1)`，T=5 只有 5 个 CTA；8k ctx 的 vis=2048 时
// 并行名次 O(vis²)=4M 比较全压在 5 个 SM 上（3090 nsys：404 µs/层×10）。
//
// 本核 `grid=(T,S)`：每个 CTA 负责一段 group 打分并写全局 `scores[T,G_max]`；
// 每个 CTA 再只对自己那段算全局名次（仍扫全部 vis 的 scores）⇒ 打分/名次
// 都按 S 并行。三段用 per-token 原子计数做**软件栅栏**：
//   score 完 → ctr[t] == S → 各 CTA 算自己切片的名次
//   rank 完  → ctr[t] == 2S → split 0 展开 selection/valid
// 只接 T≤8（grid 上限 8×8=64 CTA ≤ 68 SM，全部可驻留；不会死锁）。
// 算术与 `qsa_indexer_select_paged_body` 逐字相同（同一 warp dot、同一
// (score desc, g asc) 全序、同一展开/tail），门 = `qsa_indexer_big_compare`。
// ============================================================================
#define QSA_SPLIT_MAX_GB 1024

// 全局 scores 行的精确 top-k（split 多 CTA 档的 split0 收尾）。
// 与 big 核的 qsa_big_select_topk 同一套 radix/rank 语义，但直接读
// scores[t*G_max + g]（vis 可到 65536），不再受 CAP 窗口限制。
// 输出 out[0..k) = group id，按 (score desc, g asc) 排序。
__device__ __forceinline__ int qsa_global_select_topk(
    const float* __restrict__ sc, int n, int gb, int* __restrict__ out) {
    const int tid = threadIdx.x;
    const int nt = (int)blockDim.x;
    // shared 直接声明在本函数内（不要经 int* __restrict__ 传入；见 big 核同注）
    __shared__ int hist[256];
    __shared__ int state[5];   // valid/pos/eq_total/eq_budget/gthr
    __shared__ int digit, above;
    __shared__ int s_warp[8], s_warp_excl[8];
    __shared__ unsigned long long s_key[1024];
    if (tid == 0) {
        state[0] = 0;
        state[1] = 0;
        state[2] = 0;
        state[3] = 0;
        state[4] = 0x7fffffff;
    }
    __syncthreads();
    int lv = 0;
    for (int i = tid; i < n; i += nt) {
        if (sc[i] > QSA_NEG_INF) ++lv;
    }
    atomicAdd(&state[0], lv);
    __syncthreads();
    const int valid = state[0];
    const int k = (gb < valid) ? gb : valid;
    if (k <= 0) return 0;

    unsigned thr = 0u;
    if (valid > gb) {
        unsigned prefix = 0u;
        int ab = 0;
        for (int shift = 24; shift >= 0; shift -= 8) {
            for (int i = tid; i < 256; i += nt) hist[i] = 0;
            __syncthreads();
            const unsigned hi_mask = (shift == 24) ? 0u : (0xffffffffu << (shift + 8));
            for (int i = tid; i < n; i += nt) {
                const unsigned kk = qsa_order_key(sc[i]);
                if ((kk & hi_mask) == (prefix & hi_mask)) {
                    atomicAdd(&hist[(kk >> shift) & 255u], 1);
                }
            }
            __syncthreads();
            // 2026-12-21：256-bin 后缀扫描并行选 digit/above（旧 tid==0 串行
            // 255 步每趟 ~4-9k cycles）；同时末趟直接给出 eq_total/eq_budget，
            // 省掉旧代码对 n 的再扫一遍等值计数（连续分数下 eq_total==eq_budget）。
            int hval = 0, s_incl = 0;
            if (tid < 256) {
                hval = hist[tid];
                s_incl = hval;
                const int lane = tid & 31;
#pragma unroll
                for (int off = 1; off < 32; off <<= 1) {
                    const int y = __shfl_down_sync(0xffffffffu, s_incl, off);
                    if (lane + off < 32) s_incl += y;
                }
                if (lane == 0) s_warp[tid >> 5] = s_incl;
            }
            __syncthreads();
            if (tid < 32) {
                const int lane = tid;
                const int wt = (lane < 8) ? s_warp[lane] : 0;
                int sw = wt;
#pragma unroll
                for (int off = 1; off < 8; off <<= 1) {
                    const int y = __shfl_down_sync(0xffffffffu, sw, off);
                    if (lane + off < 8) sw += y;
                }
                if (lane < 8) s_warp_excl[lane] = sw - wt;
            }
            __syncthreads();
            if (tid < 256) {
                const int after = (s_incl - hval) + s_warp_excl[tid >> 5];
                if (hval > 0 && ab + after < gb && ab + after + hval >= gb) {
                    digit = tid;
                    above = ab + after;
                    if (shift == 0) {
                        state[2] = hval;
                        state[3] = gb - (ab + after);
                    }
                }
            }
            __syncthreads();
            prefix |= (unsigned)digit << shift;
            ab = above;
            __syncthreads();
        }
        thr = prefix;
        const int eq_budget = state[3];
        // 同分 tie-break 只在连续分数下不发生（常态 eq_total==eq_budget==1）。
        if (eq_budget > 0 && state[2] > eq_budget) {
            unsigned gpref = 0u;
            int gbelow = 0;
            for (int shift = 24; shift >= 0; shift -= 8) {
                for (int i = tid; i < 256; i += nt) hist[i] = 0;
                __syncthreads();
                const unsigned hi_mask = (shift == 24) ? 0u : (0xffffffffu << (shift + 8));
                for (int i = tid; i < n; i += nt) {
                    if (qsa_order_key(sc[i]) != thr) continue;
                    const unsigned gv = (unsigned)i;
                    if ((gv & hi_mask) == (gpref & hi_mask)) {
                        atomicAdd(&hist[(gv >> shift) & 255u], 1);
                    }
                }
                __syncthreads();
                if (tid == 0) {
                    int cum = gbelow;
                    int d = 0;
                    for (; d < 255; ++d) {
                        if (cum + hist[d] >= eq_budget) break;
                        cum += hist[d];
                    }
                    digit = d;
                    above = cum;
                }
                __syncthreads();
                gpref |= (unsigned)digit << shift;
                gbelow = above;
                __syncthreads();
            }
            if (tid == 0) state[4] = (int)gpref;
        }
        __syncthreads();
    }

    const unsigned gthr = (unsigned)state[4];
    for (int i = tid; i < n; i += nt) {
        const unsigned kk = qsa_order_key(sc[i]);
        bool take = false;
        if (valid <= gb) {
            take = sc[i] > QSA_NEG_INF;
        } else {
            if (kk > thr) take = true;
            else if (kk == thr && state[3] > 0 && ((unsigned)i <= gthr)) take = true;
        }
        if (take) {
            const int pos = atomicAdd(&state[1], 1);
            s_key[pos] = ((unsigned long long)kk << 32) | (0xFFFFFFFFu - (unsigned)i);
        }
    }
    __syncthreads();
    const int kn = state[1];
    if (kn <= 0) return 0;
    // 2026-12-21：bitonic 排序（score desc, group asc 的全序键）替代 O(k²)
    // rank（共享分数缓存下仍 40k cycles；bitonic 512 项 ~15k）。
    int n2 = 1;
    while (n2 < kn) n2 <<= 1;
    for (int i = tid; i < n2; i += nt) {
        if (i >= kn) s_key[i] = 0ull;
    }
    __syncthreads();
    for (int size = 2; size <= n2; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            if (tid < n2) {
                const int partner = tid ^ stride;
                if (partner > tid) {
                    const unsigned long long a = s_key[tid], b = s_key[partner];
                    const bool desc = ((tid & size) == 0);
                    const bool swap = desc ? (a < b) : (a > b);
                    if (swap) { s_key[tid] = b; s_key[partner] = a; }
                }
            }
            __syncthreads();
        }
    }
    for (int i = tid; i < kn; i += nt) {
        out[i] = (int)(~(unsigned)(s_key[i] & 0xffffffffull));
    }
    __syncthreads();
    return kn;
}

// ----------------------------------------------------------------------------
// paged select **多 CTA 档**（T≤8）：group 维切 S 段，全局 scores + split0 radix。
//
// 旧 split 只在 8k–16k 用，因为把 sv_all[G_max] 放 smem；本版把 rank 改成
// radix，直接读全局 scores 行 ⇒ G_max 可到 65536（262K ctx），decode 的
// T≤8 全部走这一支，不再依赖上下文分图桶。打分仍与 big 核同序：
// Hq=4/D=128 走 f16 MMA，其余 scalar；每段只写自己负责的 group。
// ----------------------------------------------------------------------------
template <typename Elem>
__device__ __forceinline__ void qsa_indexer_select_paged_split_body(
    const Elem* __restrict__ q, const Elem* __restrict__ k_cache,
    const int* __restrict__ block_table, const int* __restrict__ token_to_req,
    const int* __restrict__ visible, const int* __restrict__ logical_pos,
    int T, int G_max, int Hq, int D, int budget, int compress, int W,
    int states, int max_pages, float* __restrict__ scores,
    int* __restrict__ sel, unsigned int* __restrict__ ctr,
    int* __restrict__ selection, int* __restrict__ valid) {
    if (D > QSA_MAX_D || blockDim.x < 32 || blockDim.x > 1024 || (blockDim.x & 31) != 0) {
        __trap();
    }
    const int t = blockIdx.x;
    const int split = blockIdx.y;
    const int nsplit = gridDim.y;
    const int tid = threadIdx.x;
    const int vis = min(visible[t], G_max);
    const int gb = budget / compress;
    const int gb_eff = (gb < vis) ? gb : vis;
    const float scale = rsqrtf((float)D);
    const int req = token_to_req[t];
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nwarp = (int)(blockDim.x >> 5);
    const bool tc = (QSA_IDX_TC && sizeof(Elem) == 2 && Hq == 4 && D == 128);
    extern __shared__ float sh_float[];
    float* q_s = sh_float;  // [Hq*D] f32（scalar 档）
    __shared__ __half q_h[512];  // TC 档 Hq*D
    __shared__ int s_sel[QSA_SPLIT_MAX_GB];

    if (tc) {
        const __half* qsrc = reinterpret_cast<const __half*>(q);
        for (int i = tid; i < Hq * D; i += (int)blockDim.x) {
            q_h[i] = qsrc[(long long)t * Hq * D + i];
        }
    } else {
        for (int i = tid; i < Hq * D; i += (int)blockDim.x) {
            q_s[i] = qsa_to_float(q[(long long)t * Hq * D + i]);
        }
    }
    __syncthreads();

    // 连续切片：每 CTA 负责 [g0,g1)
    const int chunk = (vis + nsplit - 1) / nsplit;
    const int g0 = split * chunk;
    const int g1 = min(vis, g0 + chunk);
    const int cnt = (g1 > g0) ? (g1 - g0) : 0;

    auto group_row = [&](int g) -> long long {
        const int page = g / states;
        const int row = g % states;
        const int phys = (req >= 0 && page < max_pages)
                             ? block_table[req * max_pages + page]
                             : -1;
        return (phys >= 0) ? ((long long)phys * states + row) : -1;
    };

    if (tc) {
        const int gid = lane >> 2;
        const int t4 = lane & 3;
        uint32_t qa0[8], qa2[8];
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) { qa0[ks] = 0; qa2[ks] = 0; }
        if (gid < 4) {
            const __half* qr = q_h + gid * D;
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                qa0[ks] = *reinterpret_cast<const uint32_t*>(qr + ks * 16 + 2 * t4);
                qa2[ks] = *reinterpret_cast<const uint32_t*>(qr + ks * 16 + 8 + 2 * t4);
            }
        }
        const int n_tiles = (cnt + 7) / 8;
        for (int nt2 = warp; nt2 < n_tiles; nt2 += nwarp) {
            const int gbase = nt2 * 8;
            const int glane = gbase + gid;
            const long long row = (glane < cnt) ? group_row(g0 + glane) : -1;
            const __half* kb = (row >= 0)
                ? (reinterpret_cast<const __half*>(k_cache) + row * D) : nullptr;
            float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                uint32_t b[2] = {0u, 0u};
                if (kb) {
                    b[0] = *reinterpret_cast<const uint32_t*>(kb + ks * 16 + 2 * t4);
                    b[1] = *reinterpret_cast<const uint32_t*>(kb + ks * 16 + 8 + 2 * t4);
                }
                const uint32_t a[4] = {qa0[ks], 0u, qa2[ks], 0u};
                qsa_mma_f16(c, a, b);
            }
            float v0 = fmaxf(c[0], 0.0f);
            float v1 = fmaxf(c[1], 0.0f);
#pragma unroll
            for (int off = 4; off <= 8; off <<= 1) {
                v0 += __shfl_xor_sync(0xffffffffu, v0, off);
                v1 += __shfl_xor_sync(0xffffffffu, v1, off);
            }
            if (gid == 0) {
                const int og0 = gbase + 2 * t4;
                const int og1 = og0 + 1;
                if (og0 < cnt) {
                    scores[(long long)t * G_max + g0 + og0] =
                        (group_row(g0 + og0) >= 0) ? v0 * scale : QSA_NEG_INF;
                }
                if (og1 < cnt) {
                    scores[(long long)t * G_max + g0 + og1] =
                        (group_row(g0 + og1) >= 0) ? v1 * scale : QSA_NEG_INF;
                }
            }
        }
    } else {
        for (int g = warp; g < cnt; g += nwarp) {
            const int gg = g0 + g;
            const long long row = group_row(gg);
            if (row < 0) {
                if (lane == 0) scores[(long long)t * G_max + gg] = QSA_NEG_INF;
                continue;
            }
            const long long base = row * D;
            float acc = 0.0f;
            for (int h = 0; h < Hq; ++h) {
                float dot = 0.0f;
                for (int dd = lane; dd < D; dd += 32) {
                    dot = fmaf(q_s[h * D + dd], qsa_to_float(k_cache[base + dd]), dot);
                }
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    dot += __shfl_down_sync(0xffffffffu, dot, off);
                }
                dot = __shfl_sync(0xffffffffu, dot, 0);
                acc += fmaxf(dot, 0.0f);
            }
            if (lane == 0) scores[(long long)t * G_max + gg] = acc * scale;
        }
    }
    __syncthreads();
    __threadfence();
    if (tid == 0) {
        atomicAdd(&ctr[t], 1u);
        while (atomicAdd(&ctr[t], 0u) < (unsigned)nsplit) {
            __nanosleep(64);
        }
    }
    __syncthreads();
    __threadfence();
    if (split != 0) return;

    // split0：radix 阈值 + 候选 rank（全局 scores 行，vis 可到 65536）
    const int keep = qsa_global_select_topk(scores + (long long)t * G_max, vis, gb,
                                            s_sel);
    if (tid < keep) sel[t * gb + tid] = s_sel[tid];

    // ── 展开/tail/valid（与小核逐字相同，只是从全局 sel 读）──
    // 写覆盖律：tail 末端 `o_end` 是全线程同一值，填 -1 从 `o_end + tid` 起步
    // ⇒ 块内恰好覆盖 `[o_end, W)`，且 tail 槽不被 -1 踏（2026-12-15 A1）。
    const int pos = logical_pos[t];
    const int tail = compress - 1;
    const int fill_to = (W > tail) ? (W - tail) : 0;
    const int dense = min(keep * compress, fill_to);
    for (int i = tid; i < dense; i += (int)blockDim.x) {
        const int s = i / compress;
        const int j = i - s * compress;
        const int g = s_sel[s];
        if (g < 0) {
            selection[t * W + i] = -1;
        } else {
            const int idx = g * compress + j;
            selection[t * W + i] = (idx <= pos) ? idx : -1;
        }
    }
    const int complete = (pos + 1) / compress;
    const int tail_n = min(compress - 1, W - dense);
    const int o_end = dense + tail_n;
    if (tid == 0) {
        for (int j = 0; j < tail_n; ++j) {
            const int idx = complete * compress + j;
            selection[t * W + dense + j] = (idx <= pos) ? idx : -1;
        }
    }
    __syncthreads();
    for (int i = o_end + tid; i < W; i += (int)blockDim.x) {
        selection[t * W + i] = -1;
    }
    __syncthreads();
    int nv = 0;
    for (int i = tid; i < W; i += (int)blockDim.x) {
        nv += (selection[t * W + i] >= 0) ? 1 : 0;
    }
    __shared__ int nv_sh;
    if (tid == 0) nv_sh = 0;
    __syncthreads();
    atomicAdd(&nv_sh, nv);
    __syncthreads();
    if (tid == 0) valid[t] = nv_sh;
    (void)gb_eff;
}

// ============================================================================
// 长上下文 paged select（2026-12-07）：**流式 top-k**（smem 与 G 无关）
//
// 旧核把全部 G_max 个候选分数放进 dynamic smem 并做并行名次（O(G²)）：
// ctx > ~45k 时 smem 先撞墙、再往后算力也不成立。本核把候选集改成固定窗口：
//   - tile = 2048 groups：打分进 smem；
//   - 候选集 CAP=4096（score+idx）：只在「装不下」时 bitonic 排序一次
//     （全序 = score 降序、同分 group 升序），截到 gb 并把第 gb 名当阈值；
//   - 后续 tile 只追加**严格优于阈值**的候选（-inf 永不入选，与 CPU 参考同）。
// 期望 2–4 次排序/行；最坏 1 次/tile。展开/tail/valid 与旧核逐字一致。
// ============================================================================

#define QSA_BIG_TILE 2048
#define QSA_BIG_CAP 4096

__device__ __forceinline__ bool qsa_big_better(float sa, int ia, float sb, int ib) {
    return (sa > sb) || (sa == sb && ia < ib);
}

// ----------------------------------------------------------------------------
// 长上下文 big 核的**精确 top-k 选择**（2026-12-12，替换整窗 bitonic sort）
//
// 旧形态每次候选溢出都对 CAP=4096 做一遍 bitonic（78 趟屏障），在 512 短
// prompt 上已是 ~138 µs/query 的固定税，65k+ 更被放大到主成本。这里改为
// 与 split 核同源的基数阈值：
//   ① 4 趟 8-bit 直方图找第 k 大的 32-bit 全序 key（score desc, g asc）；
//   ② 收集 key > thr 者，以及 key == thr 中 g 最小的 eq_budget 个；
//   ③ 在候选集内算 rank（k ≤ gb，gb≈512），按 rank 写回 cs/ci。
// 选择集合/顺序与旧 bitonic 逐位一致；O(4·n + k²/threads) 取代 O(n log² n)
// 的整窗排序。`os/oi` 是调用方给的临时数组（动态 smem，CAP 项）。
// ----------------------------------------------------------------------------
__device__ __forceinline__ int qsa_big_select_topk(
    float* __restrict__ cs, int* __restrict__ ci, int ncand, int gb,
    float* __restrict__ os, int* __restrict__ oi) {
    const int tid = threadIdx.x;
    const int nt = (int)blockDim.x;
    // 直接在本函数内声明 shared（不经指针传入；避免编译器把跨屏障的
    // shared 读写缓存在寄存器/别名假设里 —— 2026-12-12 实测指针版在
    // CUDA_LAUNCH_BLOCKING 下会偶发 histogram 分裂）。
    __shared__ int hist[256];
    __shared__ int s_state[5];   // valid/pos/eq_total/eq_budget/gthr
    __shared__ int s_digit, s_above;
    // s_state[0]=valid, [1]=pos, [2]=eq_total, [3]=eq_budget, [4]=gthr
    if (tid == 0) {
        s_state[0] = 0;
        s_state[1] = 0;
        s_state[2] = 0;
        s_state[3] = 0;
        s_state[4] = 0x7fffffff;
    }
    __syncthreads();
    int lv = 0;
    for (int i = tid; i < ncand; i += nt) {
        if (cs[i] > QSA_NEG_INF) ++lv;
    }
    atomicAdd(&s_state[0], lv);
    __syncthreads();
    const int valid = s_state[0];
    const int k = (gb < valid) ? gb : valid;
    if (k <= 0) return 0;

    unsigned thr = 0u;
    int above = 0;
    if (valid > gb) {
        unsigned prefix = 0u;
        int ab = 0;
        for (int shift = 24; shift >= 0; shift -= 8) {
            for (int i = tid; i < 256; i += nt) hist[i] = 0;
            __syncthreads();
            const unsigned hi_mask = (shift == 24) ? 0u : (0xffffffffu << (shift + 8));
            for (int i = tid; i < ncand; i += nt) {
                const unsigned kk = qsa_order_key(cs[i]);
                if ((kk & hi_mask) == (prefix & hi_mask)) {
                    atomicAdd(&hist[(kk >> shift) & 255u], 1);
                }
            }
            __syncthreads();
            if (tid == 0) {
                int cum = ab;
                int d = 255;
                for (; d > 0; --d) {
                    if (cum + hist[d] >= gb) break;
                    cum += hist[d];
                }
                s_digit = d;
                s_above = cum;
            }
            __syncthreads();
            prefix |= (unsigned)s_digit << shift;
            ab = s_above;
            __syncthreads();
        }
        thr = prefix;
        above = ab;
        const int eq_budget = gb - above;
        if (tid == 0) s_state[3] = eq_budget;
        __syncthreads();
        if (eq_budget > 0) {
            int eq_total = 0;
            for (int i = tid; i < ncand; i += nt) {
                if (qsa_order_key(cs[i]) == thr) ++eq_total;
            }
            atomicAdd(&s_state[2], eq_total);
            __syncthreads();
            const int eq = s_state[2];
            unsigned gthr = 0xffffffffu;
            if (eq > eq_budget) {
                unsigned gpref = 0u;
                int gbelow = 0;
                for (int shift = 24; shift >= 0; shift -= 8) {
                    for (int i = tid; i < 256; i += nt) hist[i] = 0;
                    __syncthreads();
                    const unsigned hi_mask = (shift == 24) ? 0u : (0xffffffffu << (shift + 8));
                    for (int i = tid; i < ncand; i += nt) {
                        if (qsa_order_key(cs[i]) != thr) continue;
                        const unsigned gv = (unsigned)ci[i];
                        if ((gv & hi_mask) == (gpref & hi_mask)) {
                            atomicAdd(&hist[(gv >> shift) & 255u], 1);
                        }
                    }
                    __syncthreads();
                    if (tid == 0) {
                        int cum = gbelow;
                        int d = 0;
                        for (; d < 255; ++d) {
                            if (cum + hist[d] >= eq_budget) break;
                            cum += hist[d];
                        }
                        s_digit = d;
                        s_above = cum;
                    }
                    __syncthreads();
                    gpref |= (unsigned)s_digit << shift;
                    gbelow = s_above;
                    __syncthreads();
                }
                gthr = gpref;
            }
            if (tid == 0) s_state[4] = (int)gthr;
            __syncthreads();
        }
    }

    // 收集：key > thr，或 key == thr 且 g 在 eq 阈值内（g 唯一 ⇒ 恰好 eq_budget 个）
    const unsigned gthr = (unsigned)s_state[4];
    for (int i = tid; i < ncand; i += nt) {
        bool take = false;
        if (valid <= gb) {
            take = cs[i] > QSA_NEG_INF;
        } else {
            const unsigned kk = qsa_order_key(cs[i]);
            if (kk > thr) take = true;
            else if (kk == thr && s_state[3] > 0 && ((unsigned)ci[i] <= gthr)) take = true;
        }
        if (take) {
            const int pos = atomicAdd(&s_state[1], 1);
            os[pos] = cs[i];
            oi[pos] = ci[i];
        }
    }
    __syncthreads();
    const int kn = s_state[1];

    // 候选集内 rank（k ≤ gb；与旧 bitonic 的 (score desc, g asc) 全序同）
    for (int i = tid; i < kn; i += nt) {
        const float sv = os[i];
        const int ig = oi[i];
        int rank = 0;
        for (int j = 0; j < kn; ++j) {
            const float sj = os[j];
            const int jg = oi[j];
            if (sj > sv || (sj == sv && jg < ig)) ++rank;
        }
        // 写回 cs/ci：此时所有读都在 os/oi，安全
        cs[rank] = sv;
        ci[rank] = ig;
    }
    __syncthreads();
    return kn;
}

template <typename Elem>
__device__ __forceinline__ void qsa_indexer_select_paged_big_body(
    const Elem* __restrict__ q, const Elem* __restrict__ k_cache,
    const int* __restrict__ block_table, const int* __restrict__ token_to_req,
    const int* __restrict__ visible, const int* __restrict__ logical_pos,
    int T, int G_max, int Hq, int D, int budget, int compress, int W,
    int states, int max_pages, int* __restrict__ selection,
    int* __restrict__ valid) {
    if (D > QSA_MAX_D || blockDim.x < 32 || blockDim.x > 1024 || (blockDim.x & 31) != 0) {
        __trap();
    }
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int vis = min(visible[t], G_max);
    const int gb = budget / compress;
    const float scale = rsqrtf((float)D);
    const int req = token_to_req[t];

    extern __shared__ float sh[];
    float* cs = sh;                          // [CAP] 候选分数
    int* ci = (int*)(cs + QSA_BIG_CAP);      // [CAP] 候选 group id
    float* ts = (float*)(ci + QSA_BIG_CAP);  // [TILE] 本 tile 分数
    float* tmp_s = ts + QSA_BIG_TILE;        // [CAP] select 临时分数
    int* tmp_i = (int*)(tmp_s + QSA_BIG_CAP); // [CAP] select 临时 group id
    int* ncnt = (int*)(tmp_i + QSA_BIG_CAP); // [1] 追加计数

    int ncand = 0;
    float thr_s = QSA_NEG_INF;
    int thr_i = 0x7fffffff;

    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nwarp = (int)(blockDim.x >> 5);
    const bool tc = (QSA_IDX_TC && sizeof(Elem) == 2 && Hq == 4 && D == 128);
    __shared__ __half q_h[512];  // Hq*D（仅 TC 档：4×128）
    const int gid = lane >> 2;
    const int t4 = lane & 3;
    uint32_t qa0[8], qa2[8];
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) { qa0[ks] = 0; qa2[ks] = 0; }
    if (tc) {
        const __half* qsrc = reinterpret_cast<const __half*>(q);
        for (int i = tid; i < Hq * D; i += (int)blockDim.x) {
            q_h[i] = qsrc[(long long)t * Hq * D + i];
        }
        __syncthreads();
        if (gid < 4) {
            const __half* qr = q_h + gid * D;
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                qa0[ks] = *reinterpret_cast<const uint32_t*>(qr + ks * 16 + 2 * t4);
                qa2[ks] = *reinterpret_cast<const uint32_t*>(qr + ks * 16 + 8 + 2 * t4);
            }
        }
    }
    auto group_row = [&](int g) -> long long {
        const int page = g / states;
        const int row = g % states;
        const int phys = (req >= 0 && page < max_pages)
                             ? block_table[req * max_pages + page]
                             : -1;
        return (phys >= 0) ? ((long long)phys * states + row) : -1;
    };

    for (int g0 = 0; g0 < vis; g0 += QSA_BIG_TILE) {
        const int cnt = min(QSA_BIG_TILE, vis - g0);
        // ── 打分：Hq=4/D=128 走 f16 MMA（与 split 核同几何）；其余回退 scalar ──
        if (tc) {
            const int n_tiles = (cnt + 7) / 8;
            for (int nt = warp; nt < n_tiles; nt += nwarp) {
                const int gbase = nt * 8;
                const int glane = gbase + gid;
                const long long row = (glane < cnt) ? group_row(g0 + glane) : -1;
                const __half* kb = (row >= 0)
                    ? (reinterpret_cast<const __half*>(k_cache) + row * D) : nullptr;
                float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    uint32_t b[2] = {0u, 0u};
                    if (kb) {
                        b[0] = *reinterpret_cast<const uint32_t*>(kb + ks * 16 + 2 * t4);
                        b[1] = *reinterpret_cast<const uint32_t*>(kb + ks * 16 + 8 + 2 * t4);
                    }
                    const uint32_t a[4] = {qa0[ks], 0u, qa2[ks], 0u};
                    qsa_mma_f16(c, a, b);
                }
                float v0 = fmaxf(c[0], 0.0f);
                float v1 = fmaxf(c[1], 0.0f);
#pragma unroll
                for (int off = 4; off <= 8; off <<= 1) {
                    v0 += __shfl_xor_sync(0xffffffffu, v0, off);
                    v1 += __shfl_xor_sync(0xffffffffu, v1, off);
                }
                if (gid == 0) {
                    const int og0 = gbase + 2 * t4;
                    const int og1 = og0 + 1;
                    ts[og0] = (og0 < cnt && group_row(g0 + og0) >= 0)
                                  ? v0 * scale : QSA_NEG_INF;
                    ts[og1] = (og1 < cnt && group_row(g0 + og1) >= 0)
                                  ? v1 * scale : QSA_NEG_INF;
                }
            }
        } else {
            for (int g = warp; g < cnt; g += nwarp) {
                const int gg = g0 + g;
                const long long row = group_row(gg);
                if (row < 0) {
                    if (lane == 0) ts[g] = QSA_NEG_INF;
                    continue;
                }
                const long long base = row * D;
                float acc = 0.0f;
                for (int h = 0; h < Hq; ++h) {
                    const Elem* qh = q + ((long long)t * Hq + h) * D;
                    float dot = 0.0f;
                    for (int dd = lane; dd < D; dd += 32) {
                        dot = fmaf(qsa_to_float(qh[dd]), qsa_to_float(k_cache[base + dd]), dot);
                    }
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        dot += __shfl_down_sync(0xffffffffu, dot, off);
                    }
                    dot = __shfl_sync(0xffffffffu, dot, 0);
                    acc += fmaxf(dot, 0.0f);
                }
                if (lane == 0) ts[g] = acc * scale;
            }
        }
        __syncthreads();  // ts 就绪

        // ── 容量：装不下先做精确 top-k 截断（阈值随之上移）──
        if (ncand + cnt > QSA_BIG_CAP) {
            ncand = qsa_big_select_topk(cs, ci, ncand, gb, tmp_s, tmp_i);
            if (ncand >= gb) {
                thr_s = cs[gb - 1];
                thr_i = ci[gb - 1];
            } else {
                thr_s = QSA_NEG_INF;
                thr_i = 0x7fffffff;
            }
        }

        // ── 追加：只收严格优于阈值且非 -inf 的候选（tie 由全序裁决）──
        if (tid == 0) {
            *ncnt = ncand;
        }
        __syncthreads();
        for (int g = tid; g < cnt; g += (int)blockDim.x) {
            const float sv = ts[g];
            if (!(sv > QSA_NEG_INF)) {
                continue;
            }
            const int gg = g0 + g;
            if (!qsa_big_better(sv, gg, thr_s, thr_i)) {
                continue;
            }
            const int pos = atomicAdd(ncnt, 1);
            if (pos < QSA_BIG_CAP) {
                cs[pos] = sv;
                ci[pos] = gg;
            }
        }
        __syncthreads();
        ncand = *ncnt;
    }

    // ── 收尾：精确 top-k（已按 score desc/g asc 排好）、按参考语义展开 ──
    const int keep = qsa_big_select_topk(cs, ci, ncand, gb, tmp_s, tmp_i);

    // **展开 + 计数并行化**（2026-12-19）：原来整段是 `tid==0` 的串行 O(W)
    // 循环（展开 keep·compress 项 + 全行 `>=0` 普查）—— ncu 实测 3 CTA 档 42 µs /
    // 512 CTA 档 130 µs、SM 占用仅 5~16%，主成本就是单线程逐项读写整行
    // `selection[t*W..]`（W = budget+compress-1 ≈ 2k 次无缓存全局访问）。
    // 现在按候选下标 `s` 并行（每线程一段 compress 项），-1 填充与尾段同法并行;
    // 每个下标的值与原串行版逐位相同（只是写出者变了），valid 是整数计数。
    // ⚠️ 必须避开 `o/compress`（compress 是运行期值 ⇒ 除法要 20+ 指令，会把
    //    1024 线程档的寄存器顶破 64/线程 ⇒ CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES）。
    __shared__ int s_nv;
    if (tid == 0) s_nv = 0;
    __syncthreads();  // ci[] 已由 select_topk 尾屏障排好序；同时给 s_nv 归零立屏障
    const int pos = logical_pos[t];
    const int tail = compress - 1;
    const int fill_to = (W > tail) ? (W - tail) : 0;
    const int n_sel = min(keep * compress, fill_to);
    const int nt = (int)blockDim.x;
    const long long row_base = (long long)t * W;
    int nv_local = 0;
    for (int s = tid; s < keep; s += nt) {
        const int g = ci[s];
        const int base = g * compress;
        const int o0 = s * compress;
        for (int j = 0; j < compress; ++j) {
            const int o = o0 + j;
            if (o >= n_sel) break;
            const int idx = base + j;
            const int v = (idx <= pos) ? idx : -1;
            selection[row_base + o] = v;
            if (v >= 0) ++nv_local;
        }
    }
    // **尾段紧凑紧跟有效前缀**（2026-12-15 修）：旧码把 tail 写到固定
    // `[W-tail, W)`、中间填 -1，违反 sparse attention 的「有效项在前」契约
    // （attention 把上界夹到 valid[t]，keep<gb 时整段 tail 被截掉）。
    // 与小核/split 核逐位对齐：tail 放 `[n_sel, n_sel+tail_n)`，其后全 -1。
    const int complete = (pos + 1) / compress;
    const int tail_n = min(compress - 1, W - n_sel);
    const int o_end = n_sel + tail_n;
    if (tid == 0) {
        for (int j = 0; j < tail_n; ++j) {
            const int idx = complete * compress + j;
            const int v = (idx <= pos) ? idx : -1;
            selection[row_base + n_sel + j] = v;
            if (v >= 0) ++nv_local;
        }
    }
    for (int o = o_end + tid; o < W; o += nt) {
        selection[row_base + o] = -1;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        nv_local += __shfl_down_sync(0xffffffffu, nv_local, off);
    }
    if (lane == 0) atomicAdd(&s_nv, nv_local);
    __syncthreads();
    if (tid == 0) valid[t] = s_nv;

}

extern "C" __global__ void __launch_bounds__(1024) owl_qsa_indexer_select_paged_split_f16(
    const __half* __restrict__ q, const __half* __restrict__ k_cache,
    const int* __restrict__ block_table, const int* __restrict__ token_to_req,
    const int* __restrict__ visible, const int* __restrict__ logical_pos,
    int T, int G_max, int Hq, int D, int budget, int compress, int W,
    int states, int max_pages, float* __restrict__ scores,
    int* __restrict__ sel, unsigned int* __restrict__ ctr,
    int* __restrict__ selection, int* __restrict__ valid) {
    qsa_indexer_select_paged_split_body<__half>(
        q, k_cache, block_table, token_to_req, visible, logical_pos, T, G_max,
        Hq, D, budget, compress, W, states, max_pages, scores, sel, ctr,
        selection, valid);
}

extern "C" __global__ void __launch_bounds__(1024) owl_qsa_indexer_select_paged_big_f16(
    const __half* __restrict__ q, const __half* __restrict__ k_cache,
    const int* __restrict__ block_table, const int* __restrict__ token_to_req,
    const int* __restrict__ visible, const int* __restrict__ logical_pos,
    int T, int G_max, int Hq, int D, int budget, int compress, int W,
    int states, int max_pages, int* __restrict__ selection,
    int* __restrict__ valid) {
    qsa_indexer_select_paged_big_body<__half>(
        q, k_cache, block_table, token_to_req, visible, logical_pos, T, G_max,
        Hq, D, budget, compress, W, states, max_pages, selection, valid);
}

extern "C" __global__ void __launch_bounds__(1024) owl_qsa_indexer_select_paged_big_f32(
    const float* __restrict__ q, const float* __restrict__ k_cache,
    const int* __restrict__ block_table, const int* __restrict__ token_to_req,
    const int* __restrict__ visible, const int* __restrict__ logical_pos,
    int T, int G_max, int Hq, int D, int budget, int compress, int W,
    int states, int max_pages, int* __restrict__ selection,
    int* __restrict__ valid) {
    qsa_indexer_select_paged_big_body<float>(
        q, k_cache, block_table, token_to_req, visible, logical_pos, T, G_max,
        Hq, D, budget, compress, W, states, max_pages, selection, valid);
}

extern "C" __global__ void owl_qsa_indexer_select_paged_f16(
    const __half* __restrict__ q, const __half* __restrict__ k_cache,
    const int* __restrict__ block_table, const int* __restrict__ token_to_req,
    const int* __restrict__ visible, const int* __restrict__ logical_pos,
    int T, int G_max, int Hq, int D, int budget, int compress, int W,
    int states, int max_pages, int* __restrict__ selection,
    int* __restrict__ valid) {
    qsa_indexer_select_paged_body<__half>(
        q, k_cache, block_table, token_to_req, visible, logical_pos, T, G_max,
        Hq, D, budget, compress, W, states, max_pages, selection, valid);
}

extern "C" __global__ void owl_qsa_indexer_select_paged_f32(
    const float* __restrict__ q, const float* __restrict__ k_cache,
    const int* __restrict__ block_table, const int* __restrict__ token_to_req,
    const int* __restrict__ visible, const int* __restrict__ logical_pos,
    int T, int G_max, int Hq, int D, int budget, int compress, int W,
    int states, int max_pages, int* __restrict__ selection,
    int* __restrict__ valid) {
    qsa_indexer_select_paged_body<float>(
        q, k_cache, block_table, token_to_req, visible, logical_pos, T, G_max,
        Hq, D, budget, compress, W, states, max_pages, selection, valid);
}
