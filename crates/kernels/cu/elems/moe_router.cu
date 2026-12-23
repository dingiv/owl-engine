// ============================================================================
// owl 语义算子族 —— **MoE Router（softmax → stable top-k → renormalize）**
//
// Qwen4（以及多数 MoE）的 gate 语义：
//
//   logits = x · gateᵀ            （f32 累加，权重 BF16 → 装载期铸 f32）
//   probs  = softmax(logits)      （对全部 E 个 expert）
//   ids    = stable top-k(probs)  （值降序；同值取**小索引**）
//   w      = probs[ids] / Σ probs[ids]   （norm_topk_prob=1）
//            probs[ids]                  （norm_topk_prob=0）
//
// 本核只吃 **logits**（GEMM 由 `owl_matmul_nt_f32` 等负责）：一行 token 一个
// block，E 个 expert 全在 shared 里，全程 f32。
//
// ## 稳定性（与 torch.topk 的对拍口径）
// 选择键 = `(float_bits(val) << 32) | ~idx` 的 u64 最大值：
//   - exp 后概率非负 ⇒ 其 IEEE 位模式按无符号比较与数值序一致；
//   - 同值时 `~idx` 更大者 = **索引更小**者胜。
// 块内归约是固定树的 warp shuffle + shared，**确定性**（同输入同输出）。
// 已选中的槽用 `chosen[]` 掩码跳过（**不能**用 -inf 掩码：负数的位模式按
// 无符号比较反而最大，会把已选项再选一次）。
//
// ## 输出布局（单缓冲，免两输出记账）
//   `out [2, T*K] f32`：**平面布局** —— `[0, T*K)` = 槽位权重（按 t*K+j），
//   `[T*K, 2*T*K)` = expert 下标（整数 f32；`E < 2^24` 时精确）。
//   为什么不是 `[T, 2K]` 行内交错：下游 `offsets`/`dispatch`/gather 都要
//   **连续**的 ids / weights 数组；平面布局让它们直接切片（零拷贝），
//   交错布局则要额外一趟 compact 核。
//
// 约束：`E <= 1024`（shared 上限）、`1 <= K <= 32`、`T >= 1`、block = 256。
// ============================================================================

#include <cstdint>

#define OWL_ROUTER_MAX_E 1024
#define OWL_ROUTER_MAX_K 32
#define OWL_ROUTER_BLOCK 256

__device__ __forceinline__ unsigned long long owl_router_key(float v, int idx) {
    const unsigned int bits = __float_as_uint(v);
    return ((unsigned long long)bits << 32) | (unsigned int)(~idx);
}

__device__ __forceinline__ void owl_router_unkey(
    unsigned long long k, float* v, int* idx) {
    *v = __uint_as_float((unsigned int)(k >> 32));
    *idx = ~(int)(unsigned int)k;
}

// 块内 u64 最大值归约（固定树 ⇒ 确定性）。`hi/lo` 由调用方给 shared。
__device__ __forceinline__ unsigned long long owl_router_block_max(
    unsigned long long key, int tid, int nthreads, unsigned int* lo, unsigned int* hi) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const unsigned long long o = __shfl_down_sync(0xffffffffu, key, off);
        if (o > key) key = o;
    }
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nwarp = nthreads >> 5;
    if (lane == 0) {
        lo[warp] = (unsigned int)key;
        hi[warp] = (unsigned int)(key >> 32);
    }
    __syncthreads();
    if (warp == 0) {
        unsigned long long k2 = 0ull;
        if (lane < nwarp) k2 = ((unsigned long long)hi[lane] << 32) | lo[lane];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const unsigned long long o = __shfl_down_sync(0xffffffffu, k2, off);
            if (o > k2) k2 = o;
        }
        if (lane == 0) {
            lo[0] = (unsigned int)k2;
            hi[0] = (unsigned int)(k2 >> 32);
        }
    }
    __syncthreads();
    const unsigned long long best = ((unsigned long long)hi[0] << 32) | lo[0];
    __syncthreads();  // 下一轮复用 lo/hi 前先收齐
    return best;
}

// ## `lstride`（2026-12-10）
//   行跨步 = logits 的**行距**（≥ e）。router + shared-gate 合流后 logits 是
//   `[T, E+1]`（末列是 sg logit），本核只读前 E 列 ⇒ 行距 E+1 ≠ E。
//   旧契约（行距 = e）等价于 `lstride = e`，历史调用全传 e。
extern "C" __global__ void owl_moe_router_f32(
    const float* __restrict__ logits,  // [T, lstride]，前 E 列有效
    int* __restrict__ scratch,         // cnt[E] | ticket[E]（use_scratch=1 时用；自清）
    float* __restrict__ out,           // [T, 2K]（O 槽必须末位张量）
    const int t, const int e, const int lstride, const int k, const int norm_topk,
    const int use_scratch) {
    __shared__ float p[OWL_ROUTER_MAX_E];
    __shared__ float red[OWL_ROUTER_BLOCK / 32];
    __shared__ float sel_val[OWL_ROUTER_MAX_K];
    __shared__ int sel_idx[OWL_ROUTER_MAX_K];
    __shared__ float sel_sum;

    const int row = (int)blockIdx.x;
    if (row >= t) return;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nwarp = (int)(blockDim.x >> 5);
    const float* lg = logits + (size_t)row * (size_t)lstride;
    // 平面布局：权重区 [T*K)、下标区 [T*K, 2T*K)
    float* ow = out + (size_t)row * k;
    float* oi = out + (size_t)t * k + (size_t)row * k;

    // ① max(logits)（块归约，f32）
    float m = -INFINITY;
    for (int i = tid; i < e; i += (int)blockDim.x) m = fmaxf(m, lg[i]);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) m = fmaxf(m, __shfl_down_sync(0xffffffffu, m, off));
    if (lane == 0) red[warp] = m;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < nwarp) ? red[lane] : -INFINITY;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, off));
        if (lane == 0) red[0] = v;
    }
    __syncthreads();
    const float row_max = red[0];
    // **A6 修复（2026-12-16）**：`red[]` 在 ② 里被 `red[warp] = tot` 覆写。
    // 缺这条屏障时，某个还没执行到上面那行 `row_max = red[0]` 的 warp 会读到
    // **p_total**（数量级 10~300）⇒ 它的 32 个 expert 的 `exp(logit - p_total)`
    // 下溢成 0 ⇒ 该 token 的 top-k 换人（重归一化后 8 个权重整体偏移、`off[]`
    // 计数 ±1）⇒ 该 token 的 routed 输出整行错（A6：单轮单层单 token 的
    // logits 漂移 0.1~1.0）。屏障保证所有线程读到 max 之后才允许覆写。
    __syncthreads();

    // ② p = exp(logit - max)；同一份 p 既用于选择也用于权重
    float tot = 0.0f;
    for (int i = tid; i < e; i += (int)blockDim.x) {
        const float v = expf(lg[i] - row_max);
        p[i] = v;
        tot += v;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) tot += __shfl_down_sync(0xffffffffu, tot, off);
    if (lane == 0) red[warp] = tot;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < nwarp) ? red[lane] : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if (lane == 0) red[0] = v;
    }
    __syncthreads();
    const float p_total = red[0];

    // ③ 逐名次选 top-k（2026-12-21 投机 verify 优化）：旧版 K 轮块归约
    //    每轮 3+ 个 __syncthreads；这里改一次并行 rank（键为 (p bits, ~idx)，
    //    唯一全序）：rank = #{j: key[j] > key[i]}；rank<k 直接写 sel[rank]。
    //    与旧选择/槽位序逐位相同（同键定义、同降序、同小索引优先）。
    __shared__ unsigned long long skey[OWL_ROUTER_MAX_E];
    for (int i = tid; i < e; i += (int)blockDim.x) {
        skey[i] = owl_router_key(p[i], i);
    }
    __syncthreads();
    for (int i = tid; i < e; i += (int)blockDim.x) {
        const unsigned long long my = skey[i];
        int rank = 0;
        // 2026-12-23：4 路展开（只改整数计数次序，rank 和逐位相同）；E=256 时
        // 把 256 次循环压到 64 次，摊掉循环/分支开销并让 4 个 shared broadcast
        // 同时飞。仍是同键全序 ⇒ 槽位/值与旧版逐位一致。
        const int e4 = e & ~3;
        for (int j = 0; j < e4; j += 4) {
            rank += (skey[j] > my) ? 1 : 0;
            rank += (skey[j + 1] > my) ? 1 : 0;
            rank += (skey[j + 2] > my) ? 1 : 0;
            rank += (skey[j + 3] > my) ? 1 : 0;
        }
        for (int j = e4; j < e; ++j) rank += (skey[j] > my) ? 1 : 0;
        if (rank < k) {
            sel_val[rank] = p[i];
            sel_idx[rank] = i;
        }
    }
    __syncthreads();
    if (tid == 0) {
        float s = 0.0f;
        if (norm_topk) {
            for (int q = 0; q < k; ++q) s += sel_val[q];
        } else {
            s = p_total;
        }
        sel_sum = s;
        if (!(sel_sum > 0.0f)) sel_sum = 1.0f;  // 全零概率 ⇒ 权重 0（不写 NaN）
    }
    __syncthreads();

    // ④ 落盘：权重 + 下标（整数 f32），两段连续
    for (int j = tid; j < k; j += (int)blockDim.x) {
        ow[j] = sel_val[j] / sel_sum;
        oi[j] = (float)sel_idx[j];
    }
    // use_scratch=2：只产 weights/ids，跳过下面的 off 直方图/前缀。
    // paged verify 的 off 另由 bridge_front 产出，route_strided 本就不消费
    // 本核 off；`route_strided_off` 仍走 use_scratch=0 保留旧路。
    if (use_scratch == 2) return;

    // ⑤ **offsets 折进本核**（2026-12-10）：ids 已在 shared，直方图 + 前缀和
    // 只会算出与 `owl_moe_offsets_f32` **逐位相同**的整数（计数 → 升序前缀和），
    // 下游 dispatch/gather 直接用 ⇒ 每步省一发。
    // off[e] = 起始槽，off[E] = slots。
    // off 段写在**同一输出缓冲**的第三段（off[e]=起始槽、off[E]=slots）
    float* off = out + (size_t)2 * (size_t)t * (size_t)k;
    // **T>1 的全局 off（2026-12-13）**：旧版只统计本 CTA 的 token ⇒ 只能 T=1。
    // use_scratch=1 时走「全局 cnt + ticket」：各 CTA 原子加本 token 的 k 个 id，
    // `__threadfence()` 后抢票；第 t 个 CTA 做 E 步串行前缀并**自清** scratch。
    // 整数计数与前缀序 ⇒ 与 `owl_moe_offsets_f32` 逐位相同。
    if (use_scratch && scratch != nullptr) {
        int* sc = scratch;                 // cnt[E] | ticket[E]
        for (int j = tid; j < k; j += (int)blockDim.x) {
            atomicAdd(&sc[sel_idx[j]], 1);
        }
        __threadfence();
        __syncthreads();
        __shared__ int ticket_old;
        if (tid == 0) ticket_old = atomicAdd(&sc[e], 1);
        __syncthreads();
        if (ticket_old == t - 1) {
            // 先把全局计数搬到 shared（并行），前缀仍串行 —— 否则 winner 的
            // 256 次**串行全局读**（每读 ~20ns 依赖）会把这一发拖到 +5µs。
            for (int i = tid; i < e; i += (int)blockDim.x) p[i] = (float)sc[i];
            __syncthreads();
            if (tid == 0) {
                int acc = 0;
                for (int i = 0; i < e; ++i) {
                    off[i] = (float)acc;
                    acc += (int)p[i];
                }
                off[e] = (float)acc;
            }
            for (int i = tid; i <= e; i += (int)blockDim.x) sc[i] = 0;  // 自清（并行）
        }
        return;
    }
    // 旧路（T=1 正确；T>1 只含本 CTA —— 模型仍调 offsets）
    for (int i = tid; i < e; i += (int)blockDim.x) {
        int cnt = 0;
        for (int j = 0; j < k; ++j) {
            if (sel_idx[j] == i) ++cnt;
        }
        p[i] = (float)cnt;   // 复用共享 p[]（概率已用完）
    }
    __syncthreads();
    // 并行 exclusive prefix（旧版 tid==0 串行写 256 个 global float）：
    // 每 256 项一块做 warp+block scan；整数计数在 float 中精确 ⇒ 逐位同值。
    {
        const int nthr = (int)blockDim.x;
        const int nwarp = nthr >> 5;
        const int lane = tid & 31;
        const int warp = tid >> 5;
        float running = 0.0f;
        for (int base = 0; base < e; base += nthr) {
            const int idx = base + tid;
            const float orig = (idx < e) ? p[idx] : 0.0f;
            float v = orig;
            #pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const float nv = __shfl_up_sync(0xffffffffu, v, o);
                if (lane >= o) v += nv;
            }
            if (lane == 31) red[warp] = v;
            __syncthreads();
            if (warp == 0) {
                float wv = (lane < nwarp) ? red[lane] : 0.0f;
                #pragma unroll
                for (int o = 1; o < 32; o <<= 1) {
                    const float nv = __shfl_up_sync(0xffffffffu, wv, o);
                    if (lane >= o) wv += nv;
                }
                if (lane < nwarp) red[lane] = wv;
            }
            __syncthreads();
            const float prev_warps = (warp > 0) ? red[warp - 1] : 0.0f;
            if (idx < e) off[idx] = running + prev_warps + (v - orig);
            running += red[nwarp - 1];
            __syncthreads();
        }
        if (tid == 0) off[e] = running;
    }
}

// ============================================================================
// **router + rank 铺平 单发**（2026-12-14 刀 MoE 控制面）
//
// 生产 verify 档每层现在是 4 发：`router` → `rank_plan`（off/perm）→〔专家〕→ `combine`。
// 本核把前两发并成**一发**：top-k 选择与 `owl_moe_router_f32` 的体**逐字同源**
// （同一 owl_router_key/同一块归约/同一掩码），只在其 ticket 收尾相里多做
// **rank 铺平**（算法照抄 `owl_moe_rank_plan_f32`：pos = #{ (id,i) < (my,tid) }），
// 于是 disp/inv/off 与「router + rank_plan 两发」**逐位相同**。
//
// 输出（O 槽 = off，与 `MoeRankPlanF32` 同契约，避免「视图被踩」那两次事故）：
//   weights [T*K]、ids [T*K]、disp [3·T*K]、inv [T*K]、off [E+1]。
//   scratch = zeros [E+1]（cnt | ticket；常驻自清）。
//
// 约束：`T*K <= 64`（rank 在单 CTA 的 shared 里做）、`E <= 1024`、block = 256。
extern "C" __global__ void owl_moe_router_rank_f32(
    const float* __restrict__ logits,   // [T, lstride]，前 E 列有效
    int* __restrict__ scratch,          // cnt[E] | ticket[E]（自清）
    float* __restrict__ weights,        // [T*K]
    float* __restrict__ ids,            // [T*K]（整数 f32）
    float* __restrict__ disp,           // [3·T*K]：token / weight / pos
    unsigned* __restrict__ inv,         // [T*K]：pos → entry
    float* __restrict__ route,          // [T*K]：pos → expert id
    float* __restrict__ off,            // [E+1]（O 槽）
    const int t, const int e, const int lstride, const int k, const int norm_topk) {
    __shared__ float p[OWL_ROUTER_MAX_E];
    __shared__ float red[OWL_ROUTER_BLOCK / 32];
    __shared__ unsigned long long skey[OWL_ROUTER_MAX_E];
    __shared__ float sel_val[OWL_ROUTER_MAX_K];
    __shared__ int sel_idx[OWL_ROUTER_MAX_K];
    __shared__ float sel_sum;
    __shared__ float s_ids[64];
    __shared__ float s_w[64];

    const int row = (int)blockIdx.x;
    if (row >= t) return;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nwarp = (int)(blockDim.x >> 5);
    const float* lg = logits + (size_t)row * (size_t)lstride;

    // ① max
    float m = -INFINITY;
    for (int i = tid; i < e; i += (int)blockDim.x) m = fmaxf(m, lg[i]);
    #pragma unroll
    for (int off_ = 16; off_ > 0; off_ >>= 1) m = fmaxf(m, __shfl_down_sync(0xffffffffu, m, off_));
    if (lane == 0) red[warp] = m;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < nwarp) ? red[lane] : -INFINITY;
        #pragma unroll
        for (int off_ = 16; off_ > 0; off_ >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, off_));
        if (lane == 0) red[0] = v;
    }
    __syncthreads();
    const float row_max = red[0];

    // ② p = exp(logit - max)
    float tot = 0.0f;
    for (int i = tid; i < e; i += (int)blockDim.x) {
        const float v = expf(lg[i] - row_max);
        p[i] = v;
        tot += v;
    }
    #pragma unroll
    for (int off_ = 16; off_ > 0; off_ >>= 1) tot += __shfl_down_sync(0xffffffffu, tot, off_);
    if (lane == 0) red[warp] = tot;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < nwarp) ? red[lane] : 0.0f;
        #pragma unroll
        for (int off_ = 16; off_ > 0; off_ >>= 1) v += __shfl_down_sync(0xffffffffu, v, off_);
        if (lane == 0) red[0] = v;
    }
    __syncthreads();
    const float p_total = red[0];

    // ③ top-k（与 `owl_moe_router_f32` 同一份并行 rank 选择；逐位同）
    for (int i = tid; i < e; i += (int)blockDim.x) {
        skey[i] = owl_router_key(p[i], i);
    }
    __syncthreads();
    for (int i = tid; i < e; i += (int)blockDim.x) {
        const unsigned long long my = skey[i];
        int rank = 0;
        // 2026-12-23：4 路展开（只改整数计数次序，rank 和逐位相同）；E=256 时
        // 把 256 次循环压到 64 次，摊掉循环/分支开销并让 4 个 shared broadcast
        // 同时飞。仍是同键全序 ⇒ 槽位/值与旧版逐位一致。
        const int e4 = e & ~3;
        for (int j = 0; j < e4; j += 4) {
            rank += (skey[j] > my) ? 1 : 0;
            rank += (skey[j + 1] > my) ? 1 : 0;
            rank += (skey[j + 2] > my) ? 1 : 0;
            rank += (skey[j + 3] > my) ? 1 : 0;
        }
        for (int j = e4; j < e; ++j) rank += (skey[j] > my) ? 1 : 0;
        if (rank < k) {
            sel_val[rank] = p[i];
            sel_idx[rank] = i;
        }
    }
    __syncthreads();
    if (tid == 0) {
        float s = 0.0f;
        if (norm_topk) {
            for (int q = 0; q < k; ++q) s += sel_val[q];
        } else {
            s = p_total;
        }
        sel_sum = s;
        if (!(sel_sum > 0.0f)) sel_sum = 1.0f;
    }
    __syncthreads();

    // ④ 落盘（本 CTA 自己的 token 段）
    for (int j = tid; j < k; j += (int)blockDim.x) {
        weights[(size_t)row * k + j] = sel_val[j] / sel_sum;
        ids[(size_t)row * k + j] = (float)sel_idx[j];
    }

    // ⑤ 全局计数 + 抢票（与 owl_moe_router_f32 的 use_scratch 档同律）
    int* sc = scratch;
    for (int j = tid; j < k; j += (int)blockDim.x) {
        atomicAdd(&sc[sel_idx[j]], 1);
    }
    __threadfence();
    __syncthreads();
    __shared__ int ticket_old;
    if (tid == 0) ticket_old = atomicAdd(&sc[e], 1);
    __syncthreads();
    if (ticket_old != t - 1) return;

    // ⑥ **收尾相**（最后一个到齐的 CTA）：off 前缀 + rank 铺平
    for (int i = tid; i < e; i += (int)blockDim.x) p[i] = (float)sc[i];
    const int n = t * k;
    for (int i = tid; i < n && i < 64; i += (int)blockDim.x) {
        s_w[i] = weights[i];
        s_ids[i] = ids[i];
    }
    __syncthreads();
    if (tid < n && tid < 64) {
        const float my = s_ids[tid];
        const int ex = (int)my;
        if (ex >= 0 && ex < e) {
            int rank = 0;
            for (int j = 0; j < n && j < 64; ++j) {
                const float oj = s_ids[j];
                if (oj >= 0.0f && (oj < my || (oj == my && j < tid))) ++rank;
            }
            const unsigned int pos = (unsigned int)rank;
            disp[pos] = (float)(tid / k);
            disp[n + pos] = s_w[tid];
            disp[2 * n + tid] = (float)pos;
            inv[pos] = (unsigned int)tid;
            route[pos] = (float)ex;
        }
    }
    if (tid < e) {
        const float ee = (float)tid;
        int c = 0;
        for (int j = 0; j < n && j < 64; ++j) {
            const float oj = s_ids[j];
            if (oj >= 0.0f && oj < ee) ++c;
        }
        off[tid] = (float)c;
    }
    if (tid == 0) {
        int c = 0;
        for (int j = 0; j < n && j < 64; ++j) {
            if (s_ids[j] >= 0.0f) ++c;
        }
        off[e] = (float)c;
        for (int j = c; j < n && j < 64; ++j) route[j] = -1.0f;
    }
    for (int i = tid; i <= e; i += (int)blockDim.x) sc[i] = 0;  // 自清（并行）
}
