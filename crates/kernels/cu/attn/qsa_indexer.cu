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
    const float inv = rsqrtf(s[0] / (float)D + eps);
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
        const int complete = (pos + 1) / compress;
        int o = dense;
        if (d == 0) {
            for (int j = 0; j < compress - 1 && o < W; ++j, ++o) {
                const int idx = complete * compress + j;
                selection[t * W + o] = (idx <= pos) ? idx : -1;
            }
        }
        __syncthreads();
        for (int i = (d == 0 ? o : o); i < W; i += (int)blockDim.x) {
            if (i >= o) {
                selection[t * W + i] = -1;
            }
        }
        // 有效计数：块内并行归约（同旧形的"非负计数"）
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

    // 动态 smem 两块：q_s[Hq*D] + sv_all[G_max]。
    // q 在旧码里位于 group 循环内部 ⇒ 每个 CTA 每层把同一份 q 重读
    // (vis/S) 遍，NCU 的 long_scoreboard 15% 有它一份。这里一次搬入
    // f32 smem，score 段只读 smem；f16→f32 只做一次，算术序不变。
    extern __shared__ float sh_float[];
    float* q_s = sh_float;
    float* sv_all = sh_float + (size_t)Hq * (size_t)D;

    // 两段栅栏的 per-token 计数由模型侧 `u32 zeros` 在发射前清零（图内节点）
    // sel 先清零：各 CTA 重复写 -1 无害；score 栅栏后才会写 rank
    for (int i = tid; i < gb; i += (int)blockDim.x) {
        sel[t * gb + i] = -1;
    }
    for (int i = tid; i < Hq * D; i += (int)blockDim.x) {
        q_s[i] = qsa_to_float(q[(long long)t * Hq * D + i]);
    }
    __syncthreads();

    // 连续切片：每 CTA 负责 [g0,g1)；chunk 上取整，最后一段可短
    const int chunk = (vis + nsplit - 1) / nsplit;
    const int g0 = split * chunk;
    const int g1 = min(vis, g0 + chunk);

    // ── 打分（与小核同一 warp-dot 代码）──
    for (int g = g0 + warp; g < g1; g += nwarp) {
        const int page = g / states;
        const int row = g % states;
        const int phys = (req >= 0 && page < max_pages)
                             ? block_table[req * max_pages + page]
                             : -1;
        if (phys < 0) {
            if (lane == 0) {
                scores[(long long)t * G_max + g] = QSA_NEG_INF;
            }
            continue;
        }
        const long long base = ((long long)phys * states + row) * D;
        float kreg[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int dd = lane + 32 * i;
            kreg[i] = (dd < D) ? qsa_to_float(k_cache[base + dd]) : 0.0f;
        }
        float acc = 0.0f;
        for (int h = 0; h < Hq; ++h) {
            float dot = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int dd = lane + 32 * i;
                if (dd >= D) break;
                dot = fmaf(q_s[h * D + dd], kreg[i], dot);
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                dot += __shfl_down_sync(0xffffffffu, dot, off);
            }
            dot = __shfl_sync(0xffffffffu, dot, 0);
            acc += fmaxf(dot, 0.0f);
        }
        if (lane == 0) {
            scores[(long long)t * G_max + g] = acc * scale;
        }
    }
    // 计数前必须块内同步：tid0 的 threadfence 只覆盖它自己的写，其它 warp
    // 若还在写 scores，先放行计数会让别的 CTA 读到未写完的分数（2026-12-10
    // 加 smem 缓存后暴露；原全局读也有同一窗口，只是小概率）。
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

    // ── 名次：每 CTA 只算自己切片，扫全部 vis 的 scores（总序不变）──
    // **本 CTA 内缓存**（2026-12-10 第二刀）：旧式每个 g 线程都从全局重扫
    // vis 条 scores ⇒ 每 CTA O(vis²) 次 4 B 读（vis=2048 时 ~2 MiB/CTA，
    // 40 CTA/层 ~80 MiB）；而 scores[t] 只有 vis×4 B。先整体搬进 smem
    // （≤16 KiB），名次段零全局读。拷贝不改任何位型，selection 逐位不变。
    for (int i = tid; i < vis; i += (int)blockDim.x) {
        sv_all[i] = scores[(long long)t * G_max + i];
    }
    __syncthreads();
    // 名次段每 4 个线程共管一个 g：各自扫 1/4 的 vis，整数计数用
    // shfl 合并（和 = 全扫，秩完全不变）。旧映射只有前 gb 个线程干活，
    // 1024 线程里只用了 1/4。
    constexpr int RANK_TPG = 4;
    const int rank_lane = tid & (RANK_TPG - 1);
    const int rank_group = tid / RANK_TPG;
    const int rank_groups = (int)(blockDim.x / RANK_TPG);
    // ⚠️ shfl 的 mask 是整 warp：不能只让「有 g 的线程」进循环，否则
    // vis 很小时部分 lane 不参与 `__shfl_down_sync(0xffffffff,…)` ⇒ 未定义/
    // 挂死。统一跑 ceil(chunk/rank_groups) 轮；多出的线程拿最后一个 g
    // 计算但丢弃结果，保证整 warp 同进同出。
    const int rank_iters = (g1 > g0)
                               ? (g1 - g0 + rank_groups - 1) / rank_groups
                               : 0;
    for (int it = 0; it < rank_iters; ++it) {
        const int g = g0 + rank_group + it * rank_groups;
        const bool active = g < g1;
        const int gg = active ? g : (g1 - 1);
        const float sv = sv_all[gg];
        int rank = 0;
        for (int g2 = rank_lane; g2 < vis; g2 += RANK_TPG) {
            const float s2 = sv_all[g2];
            if (s2 > sv || (s2 == sv && g2 < gg)) {
                ++rank;
            }
        }
        rank += __shfl_down_sync(0xffffffffu, rank, 2);
        rank += __shfl_down_sync(0xffffffffu, rank, 1);
        if (active && rank_lane == 0 && rank < gb_eff) {
            sel[t * gb + rank] = gg;
        }
    }
    // 同上：sel 的所有写者必须先落盘，tid0 才能放行展开段。
    __syncthreads();
    __threadfence();
    if (tid == 0) {
        atomicAdd(&ctr[t], 1u);
        while (atomicAdd(&ctr[t], 0u) < 2u * (unsigned)nsplit) {
            __nanosleep(64);
        }
    }
    __syncthreads();
    __threadfence();
    if (split != 0) {
        return;
    }

    // ── 展开/tail/valid（与小核逐字相同，只是从全局 sel 读）──
    const int pos = logical_pos[t];
    const int tail = compress - 1;
    const int fill_to = (W > tail) ? (W - tail) : 0;
    const int dense = min(gb_eff * compress, fill_to);
    for (int i = tid; i < dense; i += (int)blockDim.x) {
        const int s = i / compress;
        const int j = i - s * compress;
        const int g = sel[t * gb + s];
        if (g < 0) {
            selection[t * W + i] = -1;
        } else {
            const int idx = g * compress + j;
            selection[t * W + i] = (idx <= pos) ? idx : -1;
        }
    }
    const int complete = (pos + 1) / compress;
    int o = dense;
    if (tid == 0) {
        for (int j = 0; j < compress - 1 && o < W; ++j, ++o) {
            const int idx = complete * compress + j;
            selection[t * W + o] = (idx <= pos) ? idx : -1;
        }
    }
    __syncthreads();
    for (int i = o + tid; i < W; i += (int)blockDim.x) {
        selection[t * W + i] = -1;
    }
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

// 就地 bitonic 排序（CAP 个 (score, idx)，降序 = qsa_big_better 全序）
__device__ __forceinline__ void qsa_big_sort(float* s, int* ix) {
#pragma unroll 1
    for (int k = 2; k <= QSA_BIG_CAP; k <<= 1) {
#pragma unroll 1
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = threadIdx.x; i < QSA_BIG_CAP; i += blockDim.x) {
                const int ixj = i ^ j;
                if (ixj <= i) {
                    continue;
                }
                const bool asc = ((i & k) == 0);
                const bool swap = asc
                    ? qsa_big_better(s[ixj], ix[ixj], s[i], ix[i])
                    : qsa_big_better(s[i], ix[i], s[ixj], ix[ixj]);
                if (swap) {
                    const float ts = s[i];
                    s[i] = s[ixj];
                    s[ixj] = ts;
                    const int ti = ix[i];
                    ix[i] = ix[ixj];
                    ix[ixj] = ti;
                }
            }
            __syncthreads();
        }
    }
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
    int* ncnt = (int*)(ts + QSA_BIG_TILE);   // [1] 候选计数

    int ncand = 0;
    float thr_s = QSA_NEG_INF;
    int thr_i = 0x7fffffff;

    // **全 CAP 槽清零（入口一次；2026-12-07 定谳）**：`qsa_big_sort` 是对
    // **整个 CAP** 做 bitonic 排序（无长度参），而本核只在 [0,ncand) 写候选。
    // ctx 大（gmax > BIG_GMAX）时 big 核被选中，若序列很短（如 34 tok ⇒
    // vis=9）而 CAP=4096 ⇒ 未初始化 smem 里 4000+ 个垃圾分数参与排序，
    // 会把真实候选挤出前 gb ⇒ 注意力读到垃圾 key，输出整段跑偏
    // （实测：262144 ctx + 34-token prompt 答 “user message is just 'Reason'”，
    //  同 prompt 在 8192 ctx（小核）正确）。
    for (int i = tid; i < QSA_BIG_CAP; i += (int)blockDim.x) {
        cs[i] = QSA_NEG_INF;
        ci[i] = 0x7fffffff;
    }
    __syncthreads();

    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nwarp = (int)(blockDim.x >> 5);

    for (int g0 = 0; g0 < vis; g0 += QSA_BIG_TILE) {
        const int cnt = min(QSA_BIG_TILE, vis - g0);
        // ── 打分（与旧核同式：warp 分工、每 warp 自己跑完 Hq 个 head）──
        for (int g = warp; g < cnt; g += nwarp) {
            const int gg = g0 + g;
            const int page = gg / states;
            const int row = gg % states;
            const int phys = (req >= 0 && page < max_pages)
                                 ? block_table[req * max_pages + page]
                                 : -1;
            if (phys < 0) {
                if (lane == 0) {
                    ts[g] = QSA_NEG_INF;
                }
                continue;
            }
            const long long base = ((long long)phys * states + row) * D;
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
            if (lane == 0) {
                ts[g] = acc * scale;
            }
        }
        __syncthreads();  // ts 就绪

        // ── 容量：装不下先排序截断（阈值随之上移）──
        if (ncand + cnt > QSA_BIG_CAP) {
            qsa_big_sort(cs, ci);
            int keep = 0;
            while (keep < gb && keep < ncand && cs[keep] > QSA_NEG_INF) {
                ++keep;
            }
            ncand = keep;
            // 截断后 [keep, CAP) 又是垃圾（同上）⇒ 清尾
            for (int i = tid; i < QSA_BIG_CAP; i += (int)blockDim.x) {
                if (i >= ncand) {
                    cs[i] = QSA_NEG_INF;
                    ci[i] = 0x7fffffff;
                }
            }
            __syncthreads();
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

    // ── 收尾：排序、截到 gb、按参考语义展开 ──
    qsa_big_sort(cs, ci);
    int keep = 0;
    while (keep < gb && keep < ncand && cs[keep] > QSA_NEG_INF) {
        ++keep;
    }

    if (tid == 0) {
        const int pos = logical_pos[t];
        int out_pos = 0;
        const int tail = compress - 1;
        const int fill_to = (W > tail) ? (W - tail) : 0;
        for (int s = 0; s < keep && out_pos < fill_to; ++s) {
            const int g = ci[s];
            for (int j = 0; j < compress && out_pos < fill_to; ++j) {
                const int idx = g * compress + j;
                selection[t * W + out_pos++] = (idx <= pos) ? idx : -1;
            }
        }
        while (out_pos < fill_to) {
            selection[t * W + out_pos++] = -1;
        }
        const int complete = (pos + 1) / compress;
        for (int j = 0; j < compress - 1 && out_pos < W; ++j) {
            const int idx = complete * compress + j;
            selection[t * W + out_pos++] = (idx <= pos) ? idx : -1;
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

extern "C" __global__ void owl_qsa_indexer_select_paged_split_f16(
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

extern "C" __global__ void owl_qsa_indexer_select_paged_split_f32(
    const float* __restrict__ q, const float* __restrict__ k_cache,
    const int* __restrict__ block_table, const int* __restrict__ token_to_req,
    const int* __restrict__ visible, const int* __restrict__ logical_pos,
    int T, int G_max, int Hq, int D, int budget, int compress, int W,
    int states, int max_pages, float* __restrict__ scores,
    int* __restrict__ sel, unsigned int* __restrict__ ctr,
    int* __restrict__ selection, int* __restrict__ valid) {
    qsa_indexer_select_paged_split_body<float>(
        q, k_cache, block_table, token_to_req, visible, logical_pos, T, G_max,
        Hq, D, budget, compress, W, states, max_pages, scores, sel, ctr,
        selection, valid);
}

extern "C" __global__ void owl_qsa_indexer_select_paged_big_f16(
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

extern "C" __global__ void owl_qsa_indexer_select_paged_big_f32(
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
