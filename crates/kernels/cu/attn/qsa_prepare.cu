// ============================================================================
// Qwen4 QSA paged-KV D2：prepare（raw ring store + 跨 chunk group compress）
//
// 语义锚 = `roadmap.local/qwen4-qsa-decode-paged-research.md` §3.4 + D1
// metadata（`crates/models/src/qwen4/qsa_paged.rs`）。
//
// 三个核：
//   owl_qsa_prepare_raw_f16      当前 chunk raw K → ring[slot]
//   owl_qsa_prepare_compress_f16 按 k_work 取 4 个 raw key（当前 chunk 或
//                                carry 右对齐 tail）→ mean → k_layernorm(1+w)
//                                → group 首 token RoPE → compressed[slot]
//                                （f32 输出 = 对拍档；f16out = 生产 cache）
//   owl_qsa_carry_update_f16     把本 chunk 末尾（不足 3 从 carry 补）写到
//                                下一 chunk 的 carry（右对齐）
//
// **树序依赖边**：解释器按声明树从根反推执行（无副作用队列），因此每个
// 只写缓存的核都必须在下游节点的祖先链上。三个核各带一个 `dep` 入参
// （不解引用）串成线性链：
//   K0 写主池 → dep → prepare_compress → compressed → dep → carry_update
//   → carry_len → dep → sparse_attention（读主池）。
//
// **契约**：D1 已把 work 的 seq/group/slot 和 seq_base 算好；核内不再做
// 页表/边界错误通道（kernel 无 Err）。host 必须保证：
//   - work_slot < compressed slots
//   - group 起点与 seq_base 的差 <= 3（跨 chunk 最多 3 个 carry key）
//   - carry_len[s] <= 3，carry 右对齐
//   - query_start[s] + (pos - seq_base[s]) 必须落在请求 s 的 chunk 段内
//   - D <= 256，R 偶数且 <= D
// 违反 = 编程错误（host 门应在发射前拒绝）。
//
// carry 右对齐布局：长度为 L 时，有效行 = 下标 `3-L .. 2`，
// 下标 2 = base-1，1 = base-2，0 = base-3。
// ============================================================================
#include <cuda_fp16.h>

#define QSA_MAX_D 256

extern "C" __global__ void owl_qsa_prepare_raw_f16(
    const __half* __restrict__ k,       // [T, D]
    const int* __restrict__ ring_slots, // [T]（PAD = -1）
    int T, int D,
    __half* __restrict__ ring) {        // [slots, D]
    const int t = blockIdx.x;
    const int d = threadIdx.x;
    if (t >= T || d >= D) {
        return;
    }
    const int slot = ring_slots[t];
    if (slot < 0) {
        return;
    }
    ring[(long long)slot * D + d] = k[(long long)t * D + d];
}

// 输出 dtype 二选一：f32（对拍/探针档）与 f16（生产 cache，与主 KV 同 dtype）。
// 语义逐字一致，只有写回类型不同。
template <typename OutT>
__device__ __forceinline__ void qsa_store(OutT* p, long long i, float v);

template <>
__device__ __forceinline__ void qsa_store<float>(float* p, long long i, float v) {
    p[i] = v;
}

template <>
__device__ __forceinline__ void qsa_store<__half>(__half* p, long long i, float v) {
    p[i] = __float2half(v);
}

template <typename OutT>
__device__ __forceinline__ void qsa_prepare_compress_body(
    const __half* __restrict__ k,        // [T, D] 当前 chunk（packed）
    const __half* __restrict__ carry,    // [S, 3, D] 右对齐
    const int* __restrict__ carry_len,   // [S]
    const __half* __restrict__ k_norm,   // [D]
    const __half* __restrict__ group_cos,// [W, R]
    const __half* __restrict__ group_sin,// [W, R]
    const int* __restrict__ work_seq,    // [W]
    const int* __restrict__ work_group,  // [W]
    const int* __restrict__ work_slot,   // [W]
    const int* __restrict__ seq_base,    // [S]
    const int* __restrict__ query_start, // [S+1]
    const __half* __restrict__ dep,      // 树序依赖边（不解引用）
    int T, int D, int R, int W, float eps,
    OutT* __restrict__ compressed) {     // [slots, D]
    const int w = blockIdx.x;
    const int d = threadIdx.x;
    if (w >= W || D > QSA_MAX_D || blockDim.x != (unsigned)D || R > D || (R & 1)) {
        __trap();
    }
    const int slot = work_slot[w];
    if (slot < 0) {
        return;
    }
    const int seq = work_seq[w];
    const int group = work_group[w];
    const int base = seq_base[seq];
    const int start = query_start[seq];
    const int end = query_start[seq + 1];
    const int clen = carry_len[seq];

    __shared__ float s[QSA_MAX_D];
    float sum = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int pos = group * 4 + j;
        float v = 0.0f;
        if (pos >= base) {
            // packed 下标 = 请求段首 + 段内偏移（多请求 chunk 不能只看 local）
            const int local = start + (pos - base);
            if (local >= start && local < end && local < T) {
                v = __half2float(k[(long long)local * D + d]);
            }
        } else {
            const int delta = base - pos; // 1..3
            const int ci = 3 - delta;
            if (ci >= 0 && ci < 3 && ci >= 3 - clen) {
                v = __half2float(carry[((long long)seq * 3 + ci) * D + d]);
            }
        }
        sum += v;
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
    // 先取归约结果进寄存器并加屏障，避免快的 warp 覆写 s[d] 后
    // 慢 warp 才读 s[0]（会算出随机 inv，x_0<0 时产生 NaN）。
    const float s0 = s[0];
    __syncthreads();
    const float inv = rsqrtf(s0 / (float)D + eps);
    const float x = mean * inv * (1.0f + __half2float(k_norm[d]));
    s[d] = x;
    __syncthreads();

    const int half = R / 2;
    const int co = w * R;
    if (d < half) {
        const float x1 = s[d];
        const float x2 = s[d + half];
        const float c = __half2float(group_cos[co + d]);
        const float sn = __half2float(group_sin[co + d]);
        qsa_store<OutT>(compressed, (long long)slot * D + d, x1 * c - x2 * sn);
        qsa_store<OutT>(compressed, (long long)slot * D + d + half, x2 * c + x1 * sn);
    } else if (d >= R) {
        qsa_store<OutT>(compressed, (long long)slot * D + d, s[d]);
    }
}

extern "C" __global__ void owl_qsa_prepare_compress_f16(
    const __half* __restrict__ k, const __half* __restrict__ carry,
    const int* __restrict__ carry_len, const __half* __restrict__ k_norm,
    const __half* __restrict__ group_cos, const __half* __restrict__ group_sin,
    const int* __restrict__ work_seq, const int* __restrict__ work_group,
    const int* __restrict__ work_slot, const int* __restrict__ seq_base,
    const int* __restrict__ query_start, const __half* __restrict__ dep,
    int T, int D, int R, int W, float eps, float* __restrict__ compressed) {
    qsa_prepare_compress_body<float>(k, carry, carry_len, k_norm, group_cos, group_sin,
                                     work_seq, work_group, work_slot, seq_base, query_start,
                                     dep, T, D, R, W, eps, compressed);
}

extern "C" __global__ void owl_qsa_prepare_compress_f16out(
    const __half* __restrict__ k, const __half* __restrict__ carry,
    const int* __restrict__ carry_len, const __half* __restrict__ k_norm,
    const __half* __restrict__ group_cos, const __half* __restrict__ group_sin,
    const int* __restrict__ work_seq, const int* __restrict__ work_group,
    const int* __restrict__ work_slot, const int* __restrict__ seq_base,
    const int* __restrict__ query_start, const __half* __restrict__ dep,
    int T, int D, int R, int W, float eps, __half* __restrict__ compressed) {
    qsa_prepare_compress_body<__half>(k, carry, carry_len, k_norm, group_cos, group_sin,
                                      work_seq, work_group, work_slot, seq_base, query_start,
                                      dep, T, D, R, W, eps, compressed);
}

extern "C" __global__ void owl_qsa_carry_update_f16(
    const __half* __restrict__ k,       // [T, D]
    const int* __restrict__ query_start,// [S+1]
    const int* __restrict__ seq_base,   // [S] 本 chunk 的逻辑起点
    const __half* __restrict__ carry_in,// [S, 3, D] 右对齐
    const int* __restrict__ carry_len_in,// [S]
    const __half* __restrict__ dep,    // 树序依赖边（不解引用）
    int S, int D, int T,
    __half* __restrict__ carry_out,     // [S, 3, D] 右对齐
    int* __restrict__ carry_len_out) {  // [S]
    const int seq = blockIdx.x;
    const int d = threadIdx.x;
    if (seq >= S || d >= D) {
        return;
    }
    const int start = query_start[seq];
    const int end = query_start[seq + 1];
    const int qlen = end - start;
    const int base = seq_base[seq];
    const int clen = carry_len_in[seq] < 3 ? carry_len_in[seq] : 3;
    const int out_len = (clen + qlen < 3) ? (clen + qlen) : 3;

    // 先读旧 carry（允许 carry_out == carry_in 的原地更新）。
    float cvals[3];
    #pragma unroll
    for (int ci = 0; ci < 3; ++ci) {
        cvals[ci] = (ci >= 3 - clen)
            ? __half2float(carry_in[((long long)seq * 3 + ci) * D + d])
            : 0.0f;
    }

    float vals[3];
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        vals[i] = 0.0f;
    }
    for (int i = 0; i < out_len; ++i) {
        // 目标行 dst 对应逻辑位置 p = base + qlen - out_len + i。
        const int dst = 3 - out_len + i;
        const int p = base + qlen - out_len + i;
        if (p >= base) {
            const int local = p - base;
            if (local >= 0 && local < qlen && start + local < T) {
                vals[dst] = __half2float(k[(long long)(start + local) * D + d]);
            }
        } else {
            const int ci = 3 - (base - p);
            if (ci >= 0 && ci < 3) {
                vals[dst] = cvals[ci];
            }
        }
    }
    #pragma unroll
    for (int dst = 0; dst < 3; ++dst) {
        carry_out[((long long)seq * 3 + dst) * D + d] = __float2half(vals[dst]);
    }
    if (d == 0) {
        carry_len_out[seq] = out_len;
    }
}

// ============================================================================
// 投机 verify 的 QSA carry 候选（2026-12-19）：
//   verify 图一次处理 T 行（anchor + drafts），但最终只接受前 n=m+1 行
//   （m=接受的 draft 数；n∈[1,T]）。旧路径把 carry 按全部 T 行原地推进 ⇒
//   部分接受时 carry 指向被拒 draft，下一轮压缩 group / attention 漂。
//   本核按旧 carry + 当前块前 n 行，一次算出 n=1..T 的全部 carry 候选；
//   host 收 m 后用 copy_batch 把第 n-1 份拷回主 carry/carry_len。
// ============================================================================
extern "C" __global__ void owl_qsa_spec_carry_candidates_f16(
    const __half* __restrict__ k,          // [T,D] 本块 raw indexer K
    const __half* __restrict__ carry_in,   // [S,3,D] 右对齐旧 carry
    const int* __restrict__ carry_len_in,  // [S]
    const int* __restrict__ seq_base,      // [S]
    const __half* __restrict__ dep,        // 树序依赖边（不解引用）
    int S, int D, int T,
    __half* __restrict__ carry_cand,       // [T,S,3,D]
    int* __restrict__ carry_len_cand) {    // [T,S]
    (void)dep;
    const int n = blockIdx.x + 1;          // 接受前 n 行
    const int seq = blockIdx.y;
    const int d = threadIdx.x;
    if (seq >= S || d >= D || n > T) {
        return;
    }
    const int base = seq_base[seq];
    const int clen = carry_len_in[seq] < 3 ? carry_len_in[seq] : 3;
    const int out_len = (clen + n < 3) ? (clen + n) : 3;

    float cvals[3];
#pragma unroll
    for (int ci = 0; ci < 3; ++ci) {
        cvals[ci] = (ci >= 3 - clen)
            ? __half2float(carry_in[((long long)seq * 3 + ci) * D + d])
            : 0.0f;
    }
    float vals[3] = {0.0f, 0.0f, 0.0f};
    for (int i = 0; i < out_len; ++i) {
        const int dst = 3 - out_len + i;
        const int p = base + n - out_len + i;
        if (p >= base) {
            const int local = p - base;
            if (local >= 0 && local < n) {
                vals[dst] = __half2float(k[(long long)local * D + d]);
            }
        } else {
            const int ci = 3 - (base - p);
            if (ci >= 0 && ci < 3) {
                vals[dst] = cvals[ci];
            }
        }
    }
#pragma unroll
    for (int dst = 0; dst < 3; ++dst) {
        const long long off =
            (((long long)(n - 1) * S + seq) * 3 + dst) * D + d;
        carry_cand[off] = __float2half(vals[dst]);
    }
    if (d == 0) {
        carry_len_cand[(long long)(n - 1) * S + seq] = out_len;
    }
}
