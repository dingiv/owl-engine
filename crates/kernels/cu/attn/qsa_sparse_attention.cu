// ============================================================================
// Qwen4 QSA sparse GQA attention（2026-12-04，首个 GPU 验收核）
//
// 语义锚 = `crates/models/src/qwen4/qsa_ref.rs::sparse_attention`：
//   q [T, Hq, D]（已 q_norm + RoPE）
//   k [T, Hkv, D]（已 k_norm + RoPE）
//   v [T, Hkv, D]
//   gate [T, Hq, D]（q_proj 的 per-(head,dim) gate logits）
//   selection [T, W] i32（-1 空槽；逻辑 token 下标，严格 <= t）
//   out [T, Hq, D] = Σ_j softmax(q·k/√D)_j v_j · sigmoid(gate)
//
// **契约**：selection 由调用方（host 或后续 indexer 核）预校验：
// 非空、索引在 [0,t]、行宽 W 与 valid 匹配。本核不重复做错误通道
// （kernel 无法返回 Err；服务端不得把坏 selection 送进来）。
//
// 布局：grid (T, Hq)，block D（Qwen4 D=256）。一 block 一 (t,h) 查询行，
// thread d 独占一维；f32 在线 softmax，f16 读写。D > 256 由核内 __trap
// 拒绝（Qwen4 固定 256，不为其它几何静默截断）。
// ============================================================================
#include <cuda_fp16.h>

// 块内归约 D 个乘积（保持原二分树顺序：128/64/32 跨 warp，16..1 在
// warp0 内用 syncwarp）。原实现每 key 每步一次 __syncthreads（D=256 时
// 8 次）；这里跨 warp 只剩 3 次，warp 内用 __syncwarp ⇒ 输出逐位不变。
/// 越界页号计数（页号上界门；首个现场走 printf，其余只计数）
__device__ unsigned g_qsa_attn_phys_bad = 0;

__device__ __forceinline__ float qsa_attn_dot_reduce(float prod, int d, int D,
                                                    float* __restrict__ red) {
    red[d] = prod;
    __syncthreads();
    for (int s = D / 2; s >= 32; s >>= 1) {
        if (d < s) red[d] += red[d + s];
        __syncthreads();
    }
    if (D >= 32) {
        if (d < 32) {
            for (int s = 16; s > 0; s >>= 1) {
                if (d < s) red[d] += red[d + s];
                __syncwarp();
            }
        }
    } else {
        for (int s = D / 2; s > 0; s >>= 1) {
            if (d < s) red[d] += red[d + s];
            __syncthreads();
        }
    }
    return red[0];
}


// 两 key 并行 dot：两次二分树归约共用同一组 barrier（每步同时处理
// red/red2），每 key 的加法序与单 key 版本逐位一致。
__device__ __forceinline__ float2 qsa_attn_dot2_reduce(
    float prod0, float prod1, int d, int D, float* __restrict__ red0,
    float* __restrict__ red1) {
    red0[d] = prod0;
    red1[d] = prod1;
    __syncthreads();
    for (int s = D / 2; s >= 32; s >>= 1) {
        if (d < s) {
            red0[d] += red0[d + s];
            red1[d] += red1[d + s];
        }
        __syncthreads();
    }
    float2 out;
    if (D >= 32) {
        // s=32 后 red[0..31] 是最终 32 个部分和。**每个 warp 冗余做同一棵
        // 16..1 树**（读同一组 shared），再 warp 内广播 → 省掉“warp0 算完
        // 再 __syncthreads 广播”的一条块级屏障。加法序与旧 warp0 树逐位一致。
        const int lane = d & 31;
        float v0 = red0[lane];
        float v1 = red1[lane];
        for (int s = 16; s > 0; s >>= 1) {
            v0 += __shfl_down_sync(0xffffffffu, v0, s);
            v1 += __shfl_down_sync(0xffffffffu, v1, s);
        }
        out.x = __shfl_sync(0xffffffffu, v0, 0);
        out.y = __shfl_sync(0xffffffffu, v1, 0);
    } else {
        for (int s = D / 2; s > 0; s >>= 1) {
            if (d < s) {
                red0[d] += red0[d + s];
                red1[d] += red1[d + s];
            }
            __syncthreads();
        }
        out.x = red0[0];
        out.y = red1[0];
    }
    return out;
}

extern "C" __global__ void owl_qsa_sparse_attention_f16(
    const __half* __restrict__ q,    // [T, Hq, D]
    const __half* __restrict__ k,    // [T, Hkv, D]
    const __half* __restrict__ v,    // [T, Hkv, D]
    const __half* __restrict__ gate, // [T, Hq, D]
    const int* __restrict__ selection, // [T, W]
    const int* __restrict__ valid,   // [T]
    int T, int Hq, int Hkv, int D, int W,
    __half* __restrict__ out) {      // [T, Hq, D]
    if (D > 256 || blockDim.x != (unsigned)D) {
        __trap();
    }
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    const int d = threadIdx.x;
    const int group = Hq / Hkv;
    const int kvh = h / group;

    __shared__ float red[256];
    __shared__ float red2[256];

    const float qd = __half2float(q[((long long)t * Hq + h) * D + d]);
    const float scale = rsqrtf((float)D);
    float acc = 0.0f;
    // 在线 softmax 状态**每线程一份**（同一 dot 序列 ⇒ 各线程逐位相同），
    // 不再经 shared 广播，省掉每 key 两条 __syncthreads。
    float m_run = -3.0e38f;
    float l_run = 0.0f;

    const int n_valid = valid[t];
    // 行布局 = [budget 个 group token 槽][compress-1 个 tail 槽]，-1 可出现在
    // 任意位置（不足 budget 时 group 槽先补 -1）。必须扫完整行，不能只扫前
    // n_valid 个槽。
    for (int j = 0; j < W; j += 2) {
        const int idx0 = selection[t * W + j];
        const int idx1 = (j + 1 < W) ? selection[t * W + j + 1] : -1;
        // 契约：idx <= t；这里不 trap，避免坏 selection 把长驻服务打死。
        // 调用方必须先验；验收门会显式检查越界/非因果。
        const bool ok0 = idx0 >= 0 && idx0 <= t;
        const bool ok1 = idx1 >= 0 && idx1 <= t;
        if (!ok0 && !ok1) {
            continue;
        }
        const float p0 = ok0
            ? qd * __half2float(k[((long long)idx0 * Hkv + kvh) * D + d])
            : 0.0f;
        const float p1 = ok1
            ? qd * __half2float(k[((long long)idx1 * Hkv + kvh) * D + d])
            : 0.0f;
        const float2 dots = qsa_attn_dot2_reduce(p0, p1, d, D, red, red2);
        if (ok0) {
            const float dot = dots.x * scale;
            const float m_new = fmaxf(m_run, dot);
            const float resc = __expf(m_run - m_new);
            const float p = __expf(dot - m_new);
            l_run = l_run * resc + p;
            m_run = m_new;
            acc = acc * resc + p *
                __half2float(v[((long long)idx0 * Hkv + kvh) * D + d]);
        }
        if (ok1) {
            const float dot = dots.y * scale;
            const float m_new = fmaxf(m_run, dot);
            const float resc = __expf(m_run - m_new);
            const float p = __expf(dot - m_new);
            l_run = l_run * resc + p;
            m_run = m_new;
            acc = acc * resc + p *
                __half2float(v[((long long)idx1 * Hkv + kvh) * D + d]);
        }
    }

    if (n_valid > 0 && l_run > 0.0f) {
        acc /= l_run;
    } else {
        // 空选择/全空槽：参考实现返回 Err；核内无法返回 Err，写 0 并由
        // 调用方用 selection.valid 门拒绝。绝不产生 NaN。
        acc = 0.0f;
    }
    const float g = __half2float(gate[((long long)t * Hq + h) * D + d]);
    const float gated = acc / (1.0f + __expf(-g));
    out[((long long)t * Hq + h) * D + d] = __float2half(gated);
}

// ---------------------------------------------------------------------------
// QSA indexer RoPE 表展开：half 表 [P, R/2] + pos [T] → 双半复制 [2, T, R]
//
// Qwen4 indexer kernel 要 `cos/sin [T, R]`（前 R/2 与后 R/2 同值），而
// Model 的 Rope 常驻表是 [P, R/2]（rotate-half 只存一半）。本核把当前
// token 的 pos 行展开成 duplicated 表，零 host 往返。
//
// out 布局：[0, T*R) = cos，[T*R, 2*T*R) = sin。
// pos 契约：调用方保证 0 <= pos[t] < P；核内不重复做边界门（无错误通道）。
// ---------------------------------------------------------------------------
extern "C" __global__ void owl_qsa_rope_expand_f16(
    const __half* __restrict__ cos_half, // [P, R/2]
    const __half* __restrict__ sin_half, // [P, R/2]
    const float* __restrict__ pos,       // [T]
    int T, int half, int R,
    __half* __restrict__ out) {          // [2, T, R]
    const int t = blockIdx.x;
    const int d = threadIdx.x;
    if (d >= R) {
        return;
    }
    const int p = (int)pos[t];
    const int src = p * half + (d % half);
    out[t * R + d] = cos_half[src];
    out[T * R + t * R + d] = sin_half[src];
}

// ============================================================================
// Qwen4 QSA sparse GQA attention —— paged 版（2026-12-04；2026-12-05 改 kNHD）
//
// QSA_MAX_D = 单 block 的 head_dim 上界（Qwen4 D=256；与索引核一致）。
//
// owl 主 KV **数据布局**（kv 布局统一契约 P6-A 之后的唯一布局 kNHD）：
//   K [nb, page, hkv, hd]
//   V [nb, page, hkv, hd]        （K/V 同构）
// 注：客户端**声明视图**仍是池的 classic 形（K `[nb,hkv,hd/x,page,x]` /
// V `[nb,hkv,hd,page]`，C1：shape 只做 dtype/rank 标注）；寻址一律按 kNHD
// 扁平（与 `vllm_reshape_and_cache_f16_knhd` 逐字同源），所以 x 不参与寻址。
// 历史坑：初版按已退役的 classic 布局 `[nb,hkv,hd/x,page,x]` 寻址，与生产池
// 不兼容（探针自造 classic 布局才「通过」）——2026-12-05 随 KV 接线一并修正。
//
// selection 仍是逻辑 token（0..seq_len-1），block_table 是物理块号（f32）。
//
// 逻辑 token idx：
//   page_idx = idx / page
//   off      = idx % page
//   req      = token_to_req[row]
//   phys     = block_table[req, page_idx]
//   K/V[phys, off, kvh, d]
//
// 其余语义（f32 在线 softmax、GQA、sigmoid gate）与连续版逐字一致。
// 调用方必须保证 selection 已按请求 causal；本核不拿 batch 行号当位置。
// **树序依赖边**：`dep` 不解引用，只用于把上游写核（K0 写主池 / carry 更新）
// 钉在本核的祖先链上（解释器从根反推执行，无副作用队列）。
// ============================================================================
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#define QSA_MAX_D 256

extern "C" __global__ void owl_qsa_sparse_attention_paged_f16(
    const __half* __restrict__ q,            // [T, Hq, D]
    const __half* __restrict__ k,            // [nb, page, Hkv, D]
    const __half* __restrict__ v,            // [nb, page, Hkv, D]
    const __half* __restrict__ gate,         // [T, Hq, D]
    const int* __restrict__ selection,       // [T, W]
    const int* __restrict__ valid,           // [T]
    const float* __restrict__ block_table,   // [requests, max_pages]
    const int* __restrict__ token_to_req,    // [T]
    const int* __restrict__ dep,             // 树序依赖边（不解引用；U32 承载）
    int T, int Hq, int Hkv, int D, int W, int budget,
    int page, int max_pages,
    __half* __restrict__ out) {              // [T, Hq, D]
    if (D > QSA_MAX_D || blockDim.x != (unsigned)D || page <= 0) {
        __trap();
    }
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    const int d = threadIdx.x;
    const int group = Hq / Hkv;
    const int kvh = h / group;
    const int req = token_to_req[t];

    __shared__ float red[QSA_MAX_D];
    __shared__ float red2[QSA_MAX_D];
    __shared__ int scan_g[QSA_MAX_D];
    __shared__ int scan_t[QSA_MAX_D];

    const float qd = __half2float(q[((long long)t * Hq + h) * D + d]);
    const float scale = rsqrtf((float)D);
    float acc = 0.0f;
    // 在线 softmax 状态**每线程一份**（同一 dot 序列 ⇒ 各线程逐位相同），
    // 不再经 shared 广播，省掉每 key 两条 __syncthreads。
    float m_run = -3.0e38f;
    float l_run = 0.0f;

    // selection = [budget 个 group 槽][compress-1 个 tail 槽]。短上下文
    // 下 group 区尾部与 tail 尾部都是 -1；先求两个区的最后一个非负槽，
    // 循环只走这两段（valid key 的顺序/加法序不变）。
    const int n_valid = valid[t];
    int group_end = -1;
    int tail_end = -1;
    if (n_valid >= W) {
        group_end = budget - 1;
        tail_end = W - 1;
    } else if (n_valid > 0) {
        for (int j = d; j < W; j += D) {
            if (selection[t * W + j] >= 0) {
                if (j < budget) {
                    group_end = max(group_end, j);
                } else {
                    tail_end = max(tail_end, j);
                }
            }
        }
        scan_g[d] = group_end;
        scan_t[d] = tail_end;
        __syncthreads();
        for (int s = D / 2; s > 0; s >>= 1) {
            if (d < s) {
                scan_g[d] = max(scan_g[d], scan_g[d + s]);
                scan_t[d] = max(scan_t[d], scan_t[d + s]);
            }
            __syncthreads();
        }
        group_end = scan_g[0];
        tail_end = scan_t[0];
    }
    for (int part = 0; part < 2; ++part) {
        const int begin = (part == 0) ? 0 : budget;
        const int end = (part == 0) ? group_end : tail_end;
        for (int j = begin; j <= end; j += 2) {
        const int idx0 = selection[t * W + j];
        const int idx1 = (j + 1 <= end && j + 1 < W) ? selection[t * W + j + 1] : -1;
        long long kb0 = 0, kb1 = 0;
        bool ok0 = false, ok1 = false;
        if (idx0 >= 0) {
            const int pg = idx0 / page;
            const int off = idx0 % page;
            const int phys = (req >= 0 && pg < max_pages)
                                 ? __float2int_rn(block_table[req * max_pages + pg])
                                 : -1;
            if (phys >= 0 && phys < max_pages) {
                ok0 = true;
                kb0 = (((long long)phys * page + off) * Hkv + kvh) * D + d;
            } else if (phys >= max_pages && d == 0 && atomicAdd(&g_qsa_attn_phys_bad, 1u) < 8u) {
                printf("[qsa-attn] 块表页号越界 phys=%d max_pages=%d req=%d pg=%d page=%d\n",
                       phys, max_pages, req, pg, page);
            }
        }
        if (idx1 >= 0) {
            const int pg = idx1 / page;
            const int off = idx1 % page;
            const int phys = (req >= 0 && pg < max_pages)
                                 ? __float2int_rn(block_table[req * max_pages + pg])
                                 : -1;
            if (phys >= 0 && phys < max_pages) {
                ok1 = true;
                kb1 = (((long long)phys * page + off) * Hkv + kvh) * D + d;
            } else if (phys >= max_pages && d == 0 && atomicAdd(&g_qsa_attn_phys_bad, 1u) < 8u) {
                printf("[qsa-attn] 块表页号越界 phys=%d max_pages=%d req=%d pg=%d page=%d\n",
                       phys, max_pages, req, pg, page);
            }
        }
        if (!ok0 && !ok1) {
            continue;
        }
        const float p0 = ok0 ? qd * __half2float(k[kb0]) : 0.0f;
        const float p1 = ok1 ? qd * __half2float(k[kb1]) : 0.0f;
        const float2 dots = qsa_attn_dot2_reduce(p0, p1, d, D, red, red2);
        if (ok0) {
            const float dot = dots.x * scale;
            const float m_new = fmaxf(m_run, dot);
            const float resc = __expf(m_run - m_new);
            const float p = __expf(dot - m_new);
            l_run = l_run * resc + p;
            m_run = m_new;
            acc = acc * resc + p * __half2float(v[kb0]);
        }
        if (ok1) {
            const float dot = dots.y * scale;
            const float m_new = fmaxf(m_run, dot);
            const float resc = __expf(m_run - m_new);
            const float p = __expf(dot - m_new);
            l_run = l_run * resc + p;
            m_run = m_new;
            acc = acc * resc + p * __half2float(v[kb1]);
        }
        }
    }

    if (n_valid > 0 && l_run > 0.0f) {
        acc /= l_run;
    } else {
        acc = 0.0f;
    }
    const float g = __half2float(gate[((long long)t * Hq + h) * D + d]);
    const float gated = acc / (1.0f + __expf(-g));
    out[((long long)t * Hq + h) * D + d] = __float2half(gated);
}

// ============================================================================
// **warp-per-head 前填档**（2026-12-05；nsys 定谳 30.1% GPU 时间的重写）
//
// 旧 paged 档：grid (T,Hq)、block D，每 block 一条 (t,h) 查询行；每个 key 一次
// `__syncthreads()` 树归约（D=256 ⇒ 每 key 9 次 block 同步）+ 逐 half 标量读。
// 3080 实测 T=1024 chunk、8 head/rank：24.0–35.7 ms/层。
//
// 本档：grid (T, ceil(Hq/8))、block 256 = 8 warp；一 warp 一 head，lane 持 8 维
// （16 B 向量读写）。每 key = 8 FMA + 5 步 `__shfl_down`（**零 block 同步**）
// + 每 lane 冗余在线 softmax。实测 15.95 → 1.37 ms（T=1024/Hq=8/W=512）。
//
// 选档纪律：**只对 T ≥ 2（prefill）选**；decode（T=1）保持旧档，图捕获与
// bitexact 门的数值锚不动。契约与旧档逐字一致（selection 已 causal 预校验）。
// ============================================================================
extern "C" __global__ void owl_qsa_sparse_attention_paged_warp_f16(
    const __half* __restrict__ q,            // [T, Hq, D]
    const __half* __restrict__ k,            // [nb, page, Hkv, D]
    const __half* __restrict__ v,            // [nb, page, Hkv, D]
    const __half* __restrict__ gate,         // [T, Hq, D]
    const int* __restrict__ selection,       // [T, W]
    const int* __restrict__ valid,           // [T]
    const float* __restrict__ block_table,   // [requests, max_pages]
    const int* __restrict__ token_to_req,    // [T]
    const int* __restrict__ dep,             // 树序依赖边（不解引用）
    int T, int Hq, int Hkv, int D, int W, int budget,
    int page, int max_pages,
    __half* __restrict__ out) {              // [T, Hq, D]
    if (D != 256 || blockDim.x != 256) {
        __trap();
    }
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    if (t >= T || h >= Hq) return;

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int group = Hq / Hkv;
    const int kvh = h / group;
    const int req = token_to_req[t];
    const int d0 = lane * 8;

    // selection = [budget 个 group 槽][compress-1 个 tail 槽]。decode 的
    // W 恒等于 budget+compress-1（2051），但 ctx 短时大部分槽是 -1；
    // 全行扫会白跑 4–8 倍。decode 每 block 只扫一次端点，随后只走两段。
    __shared__ int s_group_end;
    __shared__ int s_tail_end;
    if (threadIdx.x == 0) {
        int ge = -1;
        int te = -1;
        if (T == 1) {
            const int nv = valid[t];
            if (nv >= W) {
                ge = budget - 1;
                te = W - 1;
            } else if (nv > 0) {
                for (int j = 0; j < W; ++j) {
                    if (selection[t * W + j] >= 0) {
                        if (j < budget) {
                            ge = j;
                        } else {
                            te = j;
                        }
                    }
                }
            }
        } else {
            // prefill：当前路径本来就读满 W；不做逐 block 扫描（2048×Hq
            // 个 block 的 O(W) 扫描不值），保持旧口径。
            ge = budget - 1;
            te = W - 1;
        }
        s_group_end = ge;
        s_tail_end = te;
    }
    __syncthreads();

    const uint4 qv = *reinterpret_cast<const uint4*>(
        q + ((long long)t * Hq + h) * D + d0);
    const __half2* q2 = reinterpret_cast<const __half2*>(&qv);
    float qf[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __half22float2(q2[i]);
        qf[2 * i] = f.x;
        qf[2 * i + 1] = f.y;
    }

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float m = -3.0e38f;
    float l = 0.0f;
    const float scale = rsqrtf((float)D);

    // **block-per-head + 8-warp split-K**（2026-12-05 结构修复）：
    // 旧档 grid=(T, ceil(Hq/8))，decode 时只有 2 个 block、2 个 SM，
    // 每 key 串行 ⇒ 单层 382 µs。现在一个 block 负责一个 head，8 个
    // warp 各吃 1/8 的 key，block 内合并 8 份 online softmax。
    for (int part = 0; part < 2; ++part) {
        const int begin = (part == 0) ? 0 : budget;
        const int end = (part == 0) ? s_group_end : s_tail_end;
        for (int j = begin + warp; j <= end; j += 8) {
            const int idx = selection[t * W + j];
            if (idx < 0) {
                continue;
            }
            const int page_idx = idx / page;
            const int off = idx % page;
            const int phys = (req >= 0 && page_idx < max_pages)
                                 ? __float2int_rn(block_table[req * max_pages + page_idx])
                                 : -1;
            if (phys < 0) {
                continue;
            }
            if (phys >= max_pages) {
                if (d0 == 0 && atomicAdd(&g_qsa_attn_phys_bad, 1u) < 8u) {
                    printf("[qsa-attn] 块表页号越界 phys=%d max_pages=%d req=%d page_idx=%d page=%d\n",
                           phys, max_pages, req, page_idx, page);
                }
                continue;
            }
            const long long kb =
                (((long long)phys * page + off) * Hkv + kvh) * D + d0;
            const uint4 kv4 = *reinterpret_cast<const uint4*>(k + kb);
            const __half2* k2 = reinterpret_cast<const __half2*>(&kv4);
            float dot = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 f = __half22float2(k2[i]);
                dot = fmaf(qf[2 * i], f.x, dot);
                dot = fmaf(qf[2 * i + 1], f.y, dot);
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                dot += __shfl_down_sync(0xffffffffu, dot, o);
            }
            dot = __shfl_sync(0xffffffffu, dot, 0) * scale;

            const float m_new = fmaxf(m, dot);
            const float resc = __expf(m - m_new);
            const float p = __expf(dot - m_new);
            l = l * resc + p;
            m = m_new;

            const uint4 vvv_p = *reinterpret_cast<const uint4*>(v + kb);
            const __half2* v2 = reinterpret_cast<const __half2*>(&vvv_p);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 f = __half22float2(v2[i]);
                acc[2 * i] = acc[2 * i] * resc + p * f.x;
                acc[2 * i + 1] = acc[2 * i + 1] * resc + p * f.y;
            }
        }
    }

    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_acc[8][QSA_MAX_D];
    if (lane == 0) {
        s_m[warp] = m;
        s_l[warp] = l;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        s_acc[warp][d0 + i] = acc[i];
    }
    __syncthreads();

    const int d = threadIdx.x;
    float mm = -3.0e38f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        mm = fmaxf(mm, s_m[w]);
    }
    float lsum = 0.0f;
    float av = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        const float e = __expf(s_m[w] - mm);
        lsum += s_l[w] * e;
        av += s_acc[w][d] * e;
    }
    const float inv = (valid[t] > 0 && lsum > 0.0f) ? (1.0f / lsum) : 0.0f;
    const float g = __half2float(gate[((long long)t * Hq + h) * D + d]);
    const float x = av * inv;
    out[((long long)t * Hq + h) * D + d] =
        __float2half(x / (1.0f + __expf(-g)));
}

// ============================================================================
// **token-per-warp 前填档**（2026-12-07；QSA prefill 15.5 ms/层的第二刀）
//
// 上一档（`_warp_f16`）在 prefill 的姿势 = grid (T,Hq)，**一 block 一条查询
// 行**，8 warp 沿 key 切 1/8。每条查询行都把同批 K/V 行完整读一遍（只是
// 摊到 8 个 warp），相邻 token 之间没有复用 ⇒ 每层 L2 流量 ≈
// T·Hq·(K+V 每行字节)。3080 实测 15.5 ms/层 = 3.0 TFLOPS（峰值 4%）。
//
// 本档：grid (ceil(T/8), Hq)、block 256 —— 8 个 warp 各管**一个 token**，
// warp 内沿 key 串行走 online softmax（在 `__shfl` 之外每 lane 只有 8 维，
// 故**零跨 warp 归约、零 smem**）。相邻 token 的 selection 高度重叠
// （causal 前缀占多数），同一 block 的 8 warp 读同一 K/V 行 ⇒ 同一 SM 的
// L1 就把它摊薄（理论上限 1/8）。
//
// 累加序：单链 j 升序（旧档是 8 份 partial 再合并）⇒ 与参考核
// `_paged_f16` 更接近，但仍非逐位（门 = 逐 token max|Δ| ≤ 2e-3）。
//
// 选档纪律：只对 **T ≥ 8** 选（block 里 8 个 token 才吃得满）；T < 8 仍走
// warp-split 档，decode（T=1）保持 `_warp_f16` 作图锚。
// ============================================================================
extern "C" __global__ void owl_qsa_sparse_attention_paged_tok8_f16(
    const __half* __restrict__ q,            // [T, Hq, D]
    const __half* __restrict__ k,            // [nb, page, Hkv, D]
    const __half* __restrict__ v,            // [nb, page, Hkv, D]
    const __half* __restrict__ gate,         // [T, Hq, D]
    const int* __restrict__ selection,       // [T, W]
    const int* __restrict__ valid,           // [T]
    const float* __restrict__ block_table,   // [requests, max_pages]
    const int* __restrict__ token_to_req,    // [T]
    const int* __restrict__ dep,             // 树序依赖边（不解引用）
    int T, int Hq, int Hkv, int D, int W, int budget,
    int page, int max_pages,
    __half* __restrict__ out) {              // [T, Hq, D]
    if (D != 256 || blockDim.x != 256) {
        __trap();
    }
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int t = blockIdx.x * 8 + warp;     // 8 warp ↔ 8 个 token
    const int h = blockIdx.y;
    if (t >= T || h >= Hq) return;

    const int group = Hq / Hkv;
    const int kvh = h / group;
    const int req = token_to_req[t];
    const int d0 = lane * 8;

    const uint4 qv = *reinterpret_cast<const uint4*>(
        q + ((long long)t * Hq + h) * D + d0);
    const __half2* q2 = reinterpret_cast<const __half2*>(&qv);
    float qf[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __half22float2(q2[i]);
        qf[2 * i] = f.x;
        qf[2 * i + 1] = f.y;
    }

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float m = -3.0e38f;
    float l = 0.0f;
    const float scale = rsqrtf((float)D);

    // 与 `_warp_f16` 的 prefill 臂同口径：两段 = group 槽 [0,budget) +
    // tail 槽 [budget,W)；-1 与越界页照旧跳过（selection 已 causal 预校验）。
    // 2026-12-07 修复：短 ctx 的 W 可能 < budget（W = 实际可见组 + tail），
    // 旧循环固定扫到 budget-1 会越过 selection 行。group 段夹到 W。
    const int group_end = (budget < W ? budget : W) - 1;
    for (int part = 0; part < 2; ++part) {
        const int begin = (part == 0) ? 0 : budget;
        const int end = (part == 0) ? group_end : W - 1;
        if (begin > end) continue;
        for (int j = begin; j <= end; ++j) {
            const int idx = selection[t * W + j];
            if (idx < 0) {
                continue;
            }
            const int page_idx = idx / page;
            const int off = idx % page;
            const int phys = (req >= 0 && page_idx < max_pages)
                                 ? __float2int_rn(block_table[req * max_pages + page_idx])
                                 : -1;
            if (phys < 0) {
                continue;
            }
            const long long kb =
                (((long long)phys * page + off) * Hkv + kvh) * D + d0;
            const uint4 kv4 = *reinterpret_cast<const uint4*>(k + kb);
            const __half2* k2 = reinterpret_cast<const __half2*>(&kv4);
            float dot = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 f = __half22float2(k2[i]);
                dot = fmaf(qf[2 * i], f.x, dot);
                dot = fmaf(qf[2 * i + 1], f.y, dot);
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                dot += __shfl_down_sync(0xffffffffu, dot, o);
            }
            dot = __shfl_sync(0xffffffffu, dot, 0) * scale;

            const float m_new = fmaxf(m, dot);
            const float resc = __expf(m - m_new);
            const float p = __expf(dot - m_new);
            l = l * resc + p;
            m = m_new;

            const uint4 vvv_p = *reinterpret_cast<const uint4*>(v + kb);
            const __half2* v2 = reinterpret_cast<const __half2*>(&vvv_p);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 f = __half22float2(v2[i]);
                acc[2 * i] = acc[2 * i] * resc + p * f.x;
                acc[2 * i + 1] = acc[2 * i + 1] * resc + p * f.y;
            }
        }
    }

    const float inv = (valid[t] > 0 && l > 0.0f) ? (1.0f / l) : 0.0f;
    const uint4 gv = *reinterpret_cast<const uint4*>(
        gate + ((long long)t * Hq + h) * D + d0);
    const __half2* g2 = reinterpret_cast<const __half2*>(&gv);
    __half2* o2 = reinterpret_cast<__half2*>(
        out + ((long long)t * Hq + h) * D + d0);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 gf = __half22float2(g2[i]);
        const float x0 = acc[2 * i] * inv;
        const float x1 = acc[2 * i + 1] * inv;
        o2[i] = __floats2half2_rn(x0 / (1.0f + __expf(-gf.x)),
                                  x1 / (1.0f + __expf(-gf.y)));
    }
}

// ============================================================================
// **INT8 KV 档**（2026-12-06；30 系生产主档 = 双 3090 Ti，Ampere int8 原生）
//
// 与 f16 warp 档逐字同语义、同契约（selection 已 causal 预校验、f32 在线
// softmax、GQA、sigmoid gate），只有 K/V 的读取多一次反量化：
//
// 池布局（单源 = `crates/engine/src/exec/kvpage.rs` 的 INT8 码器）：
//   K [nb, page, Hkv, D] int8     Kscale [nb, page, Hkv, 8] f16（32 维一组）
//   V [nb, page, Hkv, D] int8     Vscale [nb, page, Hkv]    f16（每 token/头）
//
// 反量化：`k = k_i8 * kscale[..., d/32]`；V 的 per-token scale 折进 P
// （`p' = p·vs`），PV 仍 f32 累加 —— 与 `owl_v_append_int8_paged` 的写侧
// 约定同源（V 存 `v/scale`）。
//
// 选档：本档唯一（decode 与 prefill 同核）。INT8 档没有历史图锚/bitexact
// 门要保，故不像 f16 档那样按 T 分两档。
// ============================================================================
__device__ __forceinline__ void qsa_i8x8_to_f32(const signed char* p, float out[8]) {
    const int2 v = *reinterpret_cast<const int2*>(p);
    const unsigned lo = static_cast<unsigned>(v.x);
    const unsigned hi = static_cast<unsigned>(v.y);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        out[i] = static_cast<float>(static_cast<signed char>((lo >> (8 * i)) & 0xffu));
        out[4 + i] = static_cast<float>(static_cast<signed char>((hi >> (8 * i)) & 0xffu));
    }
}

extern "C" __global__ void owl_qsa_sparse_attention_paged_warp_int8(
    const __half* __restrict__ q,            // [T, Hq, D]
    const signed char* __restrict__ k,       // [nb, page, Hkv, D]（int8 字节）
    const __half* __restrict__ kscale,       // [nb, page, Hkv, 8]
    const signed char* __restrict__ v,       // [nb, page, Hkv, D]（int8 字节）
    const __half* __restrict__ vscale,       // [nb, page, Hkv]
    const __half* __restrict__ gate,         // [T, Hq, D]
    const int* __restrict__ selection,       // [T, W]
    const int* __restrict__ valid,           // [T]
    const float* __restrict__ block_table,   // [requests, max_pages]
    const int* __restrict__ token_to_req,    // [T]
    const int* __restrict__ dep,             // 树序依赖边（不解引用）
    int T, int Hq, int Hkv, int D, int W,
    int page, int max_pages,
    __half* __restrict__ out) {              // [T, Hq, D]
    if (D != 256 || blockDim.x != 256 || page <= 0) {
        __trap();
    }
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    // **decode 档：block-per-head + 8-warp split-K**（2026-12-07）
    // 旧档一个 block 管 8 个 head，decode T=8 只有 32 个 CTA、每 warp
    // 串行扫完整 W ⇒ 0.93ms/层。T<=8 改成一个 block 一个 head，8 个 warp
    // 各吃 1/8 key，block 内合并 8 份 online softmax。
    // prefill（T>8）保持旧档：8 warp = 8 head，K/V 行在 L1 复用。
    const bool splitk = T <= 8;
    const int h = splitk ? blockIdx.y : blockIdx.y * 8 + warp;
    if (h >= Hq) return;
    const int t = blockIdx.x;
    if (t >= T) return;
    const int group = Hq / Hkv;
    const int kvh = h / group;
    const int req = token_to_req[t];
    const int d0 = lane * 8;
    // K scale 的组号：d0 = lane*8，32 维一组 ⇒ 每 4 个 lane 共享一组。
    const int kg = d0 >> 5;
    if (kg >= 8) return;  // 结构上不可达（D=256 ⇒ lane ∈ [0,32) ⇒ kg ∈ [0,8)）

    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_acc[8][256];
    // **prefill 专用：K/V 行分段暂存**（2026-12-09）：prefill 的 8 个 warp 同属
    // 一个 kv 头（`kvh = h/group`，group=Hq/Hkv=8）⇒ 同一批 K/V 行被 8 个 warp
    // 各读一遍 = 8× L2 流量（实测整核 ~1.06 TB/s，已打满 L2）。改为
    // 「warp u 装载第 u 个 item 的整行（32 lane × 8 B）→ smem → 8 warp 共用」。
    constexpr int QSA_KV_TILE = 8;
    __shared__ signed char s_kv_k[QSA_KV_TILE][256];
    __shared__ signed char s_kv_v[QSA_KV_TILE][256];
    __shared__ int s_kv_row[QSA_KV_TILE];
    __shared__ __half s_kv_ks[QSA_KV_TILE][8];   // K 的 8 个组 scale（逐 lane 取自己那组）
    __shared__ __half s_kv_vs[QSA_KV_TILE];      // V 的 per-token scale
    // **行 + 页表进 shared**（2026-12-08）：decode 每个 item 有两次**依赖**全局
    // 载入（selection[j] → block_table[page]），~800 cycles 无处可藏 ⇒ 引擎实测
    // 101 µs/发（vis≈200）。常驻后每 item 只剩 K/V 两次 8B 载入（可流水）。
    // 静态 smem（不新增动态参数 ⇒ 所有既有发射点/契约零改动）：W≤2304、页≤1024；
    // 越界自动回退全局读（长 ctx 本来就不是延迟瓶颈）。
    __shared__ int s_sel[2304];
    __shared__ float s_bt[1024];
    const int tid_stage = (int)threadIdx.x;
    const int w_stage = W < 2304 ? W : 2304;
    const int bt_stage = max_pages < 1024 ? max_pages : 1024;
    // ⚠️ **无条件暂存**（2026-12-09 P0 定谳）：原先这段包在 `if (splitk)` 里
    // （只给 T≤8 的 decode 用），而**读取侧**（下面的 `s_sel[j]` / `s_bt[page]`）
    // 是**无条件优先读共享**的 ⇒ prefill（splitk=false）会把**未初始化的共享
    // 内存**当成 selection/页表用：garbage `phys` ⇒ K/V 池任意偏移读
    // ⇒ 概率性 `CUDA_ERROR_ILLEGAL_ADDRESS`（实测 chunk>256 才炸），
    // 且必然污染 prefill 注意力输出（被后续层稀释，金标不一定抓到）。
    // 读侧的选择逻辑不变（越界仍回退全局读），这里只把"填"补齐。
    for (int i = tid_stage; i < w_stage; i += (int)blockDim.x) {
        s_sel[i] = selection[(size_t)t * W + i];
    }
    for (int i = tid_stage; i < bt_stage; i += (int)blockDim.x) {
        s_bt[i] = block_table[(size_t)req * max_pages + i];
    }
    __syncthreads();

    const uint4 qv = *reinterpret_cast<const uint4*>(
        q + ((long long)t * Hq + h) * D + d0);
    const __half2* q2 = reinterpret_cast<const __half2*>(&qv);
    float qf[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __half22float2(q2[i]);
        qf[2 * i] = f.x;
        qf[2 * i + 1] = f.y;
    }

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float m = -3.0e38f;
    float l = 0.0f;
    const float scale = rsqrtf((float)D);

    // split-K 用**连续 chunk**而不是跨步：各 warp 的 key 区间按 0..7
    // 顺序拼接，合并顺序更接近参考的 j 升序；同时每个 warp 读连续 K/V 行。
    const int chunk = (W + 7) / 8;
    const int j0 = splitk ? warp * chunk : 0;
    const int j1_raw = splitk ? (j0 + chunk < W ? j0 + chunk : W) : W;
    // **按可见项数收束**（2026-12-08，与 split-K 正交）：selection 行是
    // 「有效项在前、末尾 -1」（indexer 行内紧凑）⇒ 把上界夹到 valid[t]：
    // 短上下文（decode vis≈25）不再扫空 chunk；本 warp 若整段在有效区之后
    // j1 <= j0，循环自然空转（merge 侧 exp(-inf-mm) 处理空分片）。
    const int nv_tok = (valid != nullptr) ? valid[t] : W;
    const int j1 = j1_raw < nv_tok ? j1_raw : nv_tok;
    if (!splitk && group == 8) {
        // ── prefill：K/V 行**一读八用** + 装载预取 + 可调段长（2026-12-09）──
        //
        // 前提 = `group == 8`（一个 block 的 8 个 warp 同属一个 kv 头）：
        // Qwen4 = Hq16/Hkv2 ✓；其它几何回落下面的逐 warp 老路径。
        //
        // 段长 `QSA_KV_TILE` 可调（8/16/…）：每段 **TILE 个 item**，由 8 个 warp
        // 均摊装载（每 warp `TILE/8` 项，各 32 lane × 8 B = 256 B K + 256 B V）。
        // 段长越大 ⇒ 屏障越稀（实测 TILE=16 明显快于 8），但暂存 smem 与
        // 预取寄存器同比增加（TILE=16 ⇒ 8 KB smem + 16 regs）。
        constexpr int KV_PER_WARP = QSA_KV_TILE / 8;
        const int u = warp;
        // m2 是 **log2 单位**的 running max（见下）
        float m2[2] = {-3.0e38f, -3.0e38f};
        float l2[2] = {0.0f, 0.0f};
        float a2[2][8] = {};

        auto resolve_row = [&](int jj) -> int {
            if (jj >= j1) return -1;
            const int idx = (jj < w_stage) ? s_sel[jj] : selection[t * W + jj];
            if (idx < 0) return -1;
            const int pi = idx / page;
            const int off = idx % page;
            const int phys = (req >= 0 && pi < max_pages)
                                 ? __float2int_rn((pi < bt_stage)
                                                      ? s_bt[pi]
                                                      : block_table[req * max_pages + pi])
                                 : -1;
            return (phys >= 0) ? (int)((long long)phys * page + off) : -1;
        };

        uint2 kraw_u[KV_PER_WARP], vraw_u[KV_PER_WARP];
        int kb_next = -1;
        // 段 0 装载（prologue）：每 warp 装自己的 KV_PER_WARP 项
        {
#pragma unroll
            for (int c = 0; c < KV_PER_WARP; ++c) {
                const int jj = j0 + u + c * 8;
                kb_next = resolve_row(jj);
                if (kb_next >= 0) {
                    kraw_u[c] = *reinterpret_cast<const uint2*>(k + (kb_next * Hkv + kvh) * D + d0);
                    vraw_u[c] = *reinterpret_cast<const uint2*>(v + (kb_next * Hkv + kvh) * D + d0);
                }
            }
        }
        // 先把第 0 段写完（这里 kb 用临时数组，避免和预取寄存器混）
        int kb_stage[KV_PER_WARP];
#pragma unroll
        for (int c = 0; c < KV_PER_WARP; ++c) {
            kb_stage[c] = resolve_row(j0 + u + c * 8);
        }
        auto store_stage = [&](const int* kb, const uint2* kr, const uint2* vr) {
#pragma unroll
            for (int c = 0; c < KV_PER_WARP; ++c) {
                const int uu = u + c * 8;
                if (kb[c] >= 0) {
                    *reinterpret_cast<uint2*>(&s_kv_k[uu][d0]) = kr[c];
                    *reinterpret_cast<uint2*>(&s_kv_v[uu][d0]) = vr[c];
                    s_kv_row[uu] = kb[c];
                    if (lane < 8) s_kv_ks[uu][lane] = kscale[((long long)kb[c] * Hkv + kvh) * 8 + lane];
                    if (lane == 0) s_kv_vs[uu] = vscale[(long long)kb[c] * Hkv + kvh];
                } else {
                    s_kv_row[uu] = -1;
                }
            }
        };
        __syncthreads();
        store_stage(kb_stage, kraw_u, vraw_u);
        __syncthreads();

        for (int j = j0; j < j1; j += QSA_KV_TILE) {
            // ① 预取下一段（global，与 ② 重叠）
            int kb_pf[KV_PER_WARP];
#pragma unroll
            for (int c = 0; c < KV_PER_WARP; ++c) {
                kb_pf[c] = resolve_row(j + QSA_KV_TILE + u + c * 8);
                if (kb_pf[c] >= 0) {
                    kraw_u[c] = *reinterpret_cast<const uint2*>(k + (kb_pf[c] * Hkv + kvh) * D + d0);
                    vraw_u[c] = *reinterpret_cast<const uint2*>(v + (kb_pf[c] * Hkv + kvh) * D + d0);
                }
            }
            // ② 计算本段 TILE 项（偶/奇两条流 + log2 单位 + ks 折到归约之后）
#pragma unroll
            for (int t2 = 0; t2 < QSA_KV_TILE; t2 += 2) {
                float dot2[2];
#pragma unroll
                for (int v2 = 0; v2 < 2; ++v2) {
                    const int tt = t2 + v2;
                    float dot = -3.0e38f;
                    if (j + tt < j1 && s_kv_row[tt] >= 0) {
                        float kf[8];
                        qsa_i8x8_to_f32(&s_kv_k[tt][d0], kf);
                        dot = 0.0f;
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            dot = fmaf(qf[i], kf[i], dot);
                        }
                    }
#pragma unroll
                    for (int o = 16; o > 0; o >>= 1) {
                        dot += __shfl_down_sync(0xffffffffu, dot, o);
                    }
                    // 空槽时 dot=-inf ⇒ 乘什么都还是 -inf，无需条件
                    const float ks = __half2float(s_kv_ks[tt][kg]);
                    dot2[v2] = __shfl_sync(0xffffffffu, dot, 0) * (ks * scale * 1.4426950408889634f);
                }
#pragma unroll
                for (int v2 = 0; v2 < 2; ++v2) {
                    const int tt = t2 + v2;
                    if (j + tt >= j1 || s_kv_row[tt] < 0) {
                        continue;
                    }
                    const float m_new = fmaxf(m2[v2], dot2[v2]);
                    const float resc = exp2f(m2[v2] - m_new);
                    const float p = exp2f(dot2[v2] - m_new);
                    l2[v2] = l2[v2] * resc + p;
                    m2[v2] = m_new;
                    float vf[8];
                    qsa_i8x8_to_f32(&s_kv_v[tt][d0], vf);
                    const float ps = p * __half2float(s_kv_vs[tt]);
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        a2[v2][i] = a2[v2][i] * resc + ps * vf[i];
                    }
                }
            }
            // ③ 写下一段
            __syncthreads();
            store_stage(kb_pf, kraw_u, vraw_u);
            __syncthreads();
        }
        // 两流 LSE 合并（空流 = -inf 语义，与 splitk 的跨 warp 合并同式）
        {
            const float mm = fmaxf(m2[0], m2[1]);
            const float e0 = exp2f(m2[0] - mm);
            const float e1 = exp2f(m2[1] - mm);
            l = l2[0] * e0 + l2[1] * e1;
            m = mm;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc[i] = a2[0][i] * e0 + a2[1][i] * e1;
            }
        }
    } else {
    for (int j = j0; j < j1; ++j) {
        const int idx = (j < w_stage) ? s_sel[j] : selection[t * W + j];
        if (idx < 0) {
            continue;
        }
        const int page_idx = idx / page;
        const int off = idx % page;
        const int phys = (req >= 0 && page_idx < max_pages)
                             ? __float2int_rn(
                                   (page_idx < bt_stage)
                                       ? s_bt[page_idx]
                                       : block_table[req * max_pages + page_idx])
                             : -1;
        if (phys < 0) {
            continue;
        }
        const long long row = (long long)phys * page + off;
        const long long kb = (row * Hkv + kvh) * D + d0;
        const float ks = __half2float(kscale[(row * Hkv + kvh) * 8 + kg]);
        const float vs = __half2float(vscale[row * Hkv + kvh]);

        float kf[8];
        qsa_i8x8_to_f32(k + kb, kf);
        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            dot = fmaf(qf[i], kf[i] * ks, dot);
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            dot += __shfl_down_sync(0xffffffffu, dot, o);
        }
        dot = __shfl_sync(0xffffffffu, dot, 0) * scale;

        const float m_new = fmaxf(m, dot);
        const float resc = __expf(m - m_new);
        const float p = __expf(dot - m_new);
        l = l * resc + p;
        m = m_new;

        float vf[8];
        qsa_i8x8_to_f32(v + kb, vf);
        // V 的 per-token scale 折进 P：分子仍是 Σ p·v，softmax 分母用未缩放的 p。
        const float ps = p * vs;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[i] = acc[i] * resc + ps * vf[i];
        }
    }
    }

    if (splitk) {
        if (lane == 0) {
            s_m[warp] = m;
            s_l[warp] = l;
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            s_acc[warp][d0 + i] = acc[i];
        }
        __syncthreads();

        const int d = threadIdx.x;
        float mm = -3.0e38f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            mm = fmaxf(mm, s_m[w]);
        }
        float lsum = 0.0f;
        float av = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            const float e = __expf(s_m[w] - mm);
            lsum += s_l[w] * e;
            av += s_acc[w][d] * e;
        }
        const float inv = (valid[t] > 0 && lsum > 0.0f) ? (1.0f / lsum) : 0.0f;
        const float g = __half2float(gate[((long long)t * Hq + h) * D + d]);
        const float x = av * inv;
        out[((long long)t * Hq + h) * D + d] =
            __float2half(x / (1.0f + __expf(-g)));
        return;
    }

    const float inv = (valid[t] > 0 && l > 0.0f) ? (1.0f / l) : 0.0f;
    const uint4 gv = *reinterpret_cast<const uint4*>(
        gate + ((long long)t * Hq + h) * D + d0);
    const __half2* g2 = reinterpret_cast<const __half2*>(&gv);
    __half2 o2[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 g = __half22float2(g2[i]);
        const float x = acc[2 * i] * inv;
        const float y = acc[2 * i + 1] * inv;
        o2[i] = __floats2half2_rn(x / (1.0f + __expf(-g.x)),
                                  y / (1.0f + __expf(-g.y)));
    }
    *reinterpret_cast<uint4*>(out + ((long long)t * Hq + h) * D + d0) =
        *reinterpret_cast<const uint4*>(o2);
}


// ============================================================================

// ============================================================================
// **INT8 KV decode：跨 CTA split-K + LSE merge**（2026-12-07）
//
// 形态对齐 vLLM qsa_splitk / Strata qsa_decode_attn：
//   score CTA = (T, Hkv, split)，每 CTA 只吃 selection 的一段 W/splits；
//   写 partial_out[splits,T,Hkv,G,D] + m/l；
//   merge CTA = (T,Hkv) 合并 splits，做 gate，写 out。
// 这样 decode T=8/Hkv=8/splits=8 ⇒ 512 个 score CTA，吃满 SM。
// ============================================================================
extern "C" __global__ void owl_qsa_sparse_attention_paged_int8_split(
    const __half* __restrict__ q, const signed char* __restrict__ k,
    const __half* __restrict__ kscale, const signed char* __restrict__ v,
    const __half* __restrict__ vscale, const __half* __restrict__ gate,
    const int* __restrict__ selection, const int* __restrict__ valid,
    const float* __restrict__ block_table, const int* __restrict__ token_to_req,
    const int* __restrict__ dep,
    int T, int Hq, int Hkv, int D, int W, int page, int max_pages, int splits,
    float* __restrict__ part) { // [splits,T,Hkv,G,D+2]
    if (D != 256 || blockDim.x != 256 || page <= 0) __trap();
    const int t = blockIdx.x, kvh = blockIdx.y, sp = blockIdx.z;
    if (t >= T || kvh >= Hkv || sp >= splits) return;
    const int G = Hq / Hkv;
    if (G < 1 || G > 8) __trap(); // G=Hq/Hkv：Qwen4 档 G=8（27B 档 G=4）
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int chunk = (W + splits - 1) / splits;
    const int j0 = sp * chunk;
    const int j1 = min(W, j0 + chunk);
    const int n_here = j1 - j0;
    const int req = token_to_req[t];
    extern __shared__ float sm[];
    float* scores = sm;                    // [G][chunk]
    float* qf = scores + (size_t)G * chunk; // [G][D]
    float* of = qf + (size_t)G * D;        // [G][D]
    float* red = of + (size_t)G * D;       // [G][8]
    float* lsum = red + (size_t)G * 8;     // [G]
    const long long pbase = ((long long)sp * T + t) * Hkv + kvh;
    const int stride = D + 2;

    for (int i = tid; i < G * D; i += 256) {
        const int g = i / D, d = i - g * D;
        qf[i] = __half2float(q[((long long)t * Hq + kvh * G + g) * D + d]);
    }
    for (int i = tid; i < G * chunk; i += 256) scores[i] = -3.0e38f;
    if (n_here <= 0) {
        for (int i = tid; i < G * D; i += 256) of[i] = 0.0f;
        __syncthreads();
        if (tid < G) {
            part[(pbase * G + tid) * stride + D] = -3.0e38f;
            part[(pbase * G + tid) * stride + D + 1] = 0.0f;
        }
        for (int i = tid; i < G * D; i += 256) {
            const int g = i / D, d = i - g * D;
            part[(pbase * G + g) * stride + d] = 0.0f;
        }
        return;
    }

    const float scale = rsqrtf((float)D);
    for (int j = j0 + tid; j < j1; j += 256) {
        const int idx = selection[(size_t)t * W + j];
        if (idx < 0) continue;
        const int page_idx = idx / page, off = idx % page;
        const int phys = (req >= 0 && page_idx < max_pages)
                             ? __float2int_rn(block_table[(size_t)req * max_pages + page_idx]) : -1;
        if (phys < 0) continue;
        const long long row = (long long)phys * page + off;
        const long long kb = (row * Hkv + kvh) * D;
        const int lj = j - j0;
        for (int g = 0; g < G; ++g) {
            float dot = 0.0f;
            for (int d0 = 0; d0 < D; d0 += 8) {
                const float ks = __half2float(kscale[(row * Hkv + kvh) * 8 + (d0 >> 5)]);
                float kf[8];
                qsa_i8x8_to_f32(k + kb + d0, kf);
                const float* qq = qf + (size_t)g * D + d0;
#pragma unroll
                for (int i = 0; i < 8; ++i) dot = fmaf(qq[i], kf[i] * ks, dot);
            }
            scores[(size_t)g * chunk + lj] = dot * scale;
        }
    }
    __syncthreads();

    for (int g = 0; g < G; ++g) {
        float lm = -3.0e38f;
        for (int l = tid; l < chunk; l += 256) lm = fmaxf(lm, scores[(size_t)g * chunk + l]);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) lm = fmaxf(lm, __shfl_down_sync(0xffffffffu, lm, o));
        if (lane == 0) red[g * 8 + warp] = lm;
        __syncthreads();
        if (tid < G) {
            float m = -3.0e38f;
#pragma unroll
            for (int w = 0; w < 8; ++w) m = fmaxf(m, red[tid * 8 + w]);
            red[G * 8 + tid] = m;
        }
        __syncthreads();
        const float mx = red[G * 8 + g];
        float ls = 0.0f;
        for (int l = tid; l < chunk; l += 256) {
            const float sv = scores[(size_t)g * chunk + l];
            if (sv > -1.0e30f) ls += __expf(sv - mx);
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) ls += __shfl_down_sync(0xffffffffu, ls, o);
        if (lane == 0) red[g * 8 + warp] = ls;
        __syncthreads();
        if (tid < G) {
            float s = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) s += red[tid * 8 + w];
            lsum[tid] = s;
        }
        __syncthreads();
        if (tid == g) {
            part[(pbase * G + g) * stride + D] = red[G * 8 + g];
            part[(pbase * G + g) * stride + D + 1] = lsum[g];
        }
        const float inv = lsum[g] > 0.0f ? 1.0f / lsum[g] : 0.0f;
        for (int l = tid; l < chunk; l += 256) {
            const float sv = scores[(size_t)g * chunk + l];
            scores[(size_t)g * chunk + l] = (sv > -1.0e30f) ? __expf(sv - mx) * inv : 0.0f;
        }
        __syncthreads();
    }

    for (int i = tid; i < G * D; i += 256) of[i] = 0.0f;
    __syncthreads();
    const int h = tid / (D / 4), d0 = (tid % (D / 4)) * 4;
    if (h < G) {
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
        for (int l = 0; l < chunk; ++l) {
            const float p = scores[(size_t)h * chunk + l];
            if (p == 0.0f) continue;
            const int j = j0 + l;
            if (j >= j1) continue;
            const int idx = selection[(size_t)t * W + j];
            if (idx < 0) continue;
            const int page_idx = idx / page, off = idx % page;
            const int phys = (req >= 0 && page_idx < max_pages)
                                 ? __float2int_rn(block_table[(size_t)req * max_pages + page_idx]) : -1;
            if (phys < 0) continue;
            const long long row = (long long)phys * page + off;
            const long long vb = (row * Hkv + kvh) * D + d0;
            const float vs = __half2float(vscale[row * Hkv + kvh]);
            const int raw = *reinterpret_cast<const int*>(v + vb);
            for (int i = 0; i < 4; ++i) {
                const signed char sc = (signed char)((raw >> (8 * i)) & 0xFF);
                acc[i] = fmaf(p * vs, (float)sc, acc[i]);
            }
        }
        for (int i = 0; i < 4; ++i) of[(size_t)h * D + d0 + i] = acc[i];
    }
    __syncthreads();
    for (int i = tid; i < G * D; i += 256) {
        const int g = i / D, d = i - g * D;
        part[(pbase * G + g) * stride + d] = of[i];
    }
}

extern "C" __global__ void owl_qsa_sparse_attention_paged_int8_merge(
    const float* __restrict__ part, // [splits,T,Hkv,G,D+2]
    const __half* __restrict__ gate,
    int T, int Hq, int Hkv, int D, int splits,
    __half* __restrict__ out) {
    const int t = blockIdx.x, kvh = blockIdx.y;
    if (t >= T || kvh >= Hkv || D != 256 || blockDim.x != 256) return;
    const int G = Hq / Hkv;
    const int tid = threadIdx.x;
    const int h = tid / (D / 4), d0 = (tid % (D / 4)) * 4;
    if (h >= G) return;
    const int stride = D + 2;
    const int base = ((t * Hkv + kvh) * G + h) * stride;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    float mm = -3.0e38f;
    for (int sp = 0; sp < splits; ++sp) {
        const float* p = part + (((long long)sp * T + t) * Hkv + kvh) * G * stride + base;
        mm = fmaxf(mm, p[D]);
    }
    float lsum = 0.0f;
    for (int sp = 0; sp < splits; ++sp) {
        const float* p = part + (((long long)sp * T + t) * Hkv + kvh) * G * stride + base;
        const float e = __expf(p[D] - mm);
        lsum += p[D + 1] * e;
        for (int i = 0; i < 4; ++i) acc[i] = fmaf(p[d0 + i], e, acc[i]);
    }
    const float inv = lsum > 0.0f ? 1.0f / lsum : 0.0f;
    for (int i = 0; i < 4; ++i) {
        const int d = d0 + i;
        const float g = __half2float(gate[((long long)t * Hq + kvh * G + h) * D + d]);
        const float x = acc[i] * inv / (1.0f + __expf(-g));
        out[((long long)t * Hq + kvh * G + h) * D + d] = __float2half(x);
    }
}

// ============================================================================
// **FP8 KV 档**（2026-12-06；40 系生产主档 = Ada，e4m3 转换原生）
//
// 池布局（单源 = `cu/attn/reshape_and_cache_fp8kv.cu` 与
// `engine/mem/state.rs` 的 fp8 叶）：K/V 均为 e4m3，kNHD 扁平
// `[nb, page, Hkv, D]` 1 B/elem。**无 scale**（写者 = `__nv_fp8_e4m3` SATFINITE
// 直接转换，池里没有 scale 平面 —— 与 INT8 档不同）。
//
// 语义/契约与 f16 warp 档逐字一致；读入即 `__nv_cvt_fp8_to_halfraw` 转 half，
// f32 在线 softmax / 累加（与 `pagedattention_f16.cu` 的 KV_FP8 臂同 idiom）。
// decode 与 prefill 同核（FP8 档没有历史图锚）。
// ============================================================================
__device__ __forceinline__ void qsa_fp8x8_to_f32(const unsigned char* p, float out[8]) {
    const uint2 v = *reinterpret_cast<const uint2*>(p);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const unsigned short pair0 = (unsigned short)((v.x >> (16 * i)) & 0xffffu);
        const unsigned short pair1 = (unsigned short)((v.y >> (16 * i)) & 0xffffu);
        const __half2_raw r0 = __nv_cvt_fp8x2_to_halfraw2(pair0, __NV_E4M3);
        const __half2_raw r1 = __nv_cvt_fp8x2_to_halfraw2(pair1, __NV_E4M3);
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&r0));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&r1));
        out[2 * i] = f0.x;
        out[2 * i + 1] = f0.y;
        out[4 + 2 * i] = f1.x;
        out[4 + 2 * i + 1] = f1.y;
    }
}

extern "C" __global__ void owl_qsa_sparse_attention_paged_warp_fp8(
    const __half* __restrict__ q,            // [T, Hq, D]
    const unsigned char* __restrict__ k,     // e4m3 [nb, page, Hkv, D]
    const unsigned char* __restrict__ v,     // e4m3 [nb, page, Hkv, D]
    const __half* __restrict__ gate,         // [T, Hq, D]
    const int* __restrict__ selection,       // [T, W]
    const int* __restrict__ valid,           // [T]
    const float* __restrict__ block_table,   // [requests, max_pages]
    const int* __restrict__ token_to_req,    // [T]
    const int* __restrict__ dep,             // 树序依赖边（不解引用）
    int T, int Hq, int Hkv, int D, int W,
    int page, int max_pages,
    __half* __restrict__ out) {              // [T, Hq, D]
    if (D != 256 || blockDim.x != 256 || page <= 0) {
        __trap();
    }
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int h = blockIdx.y * 8 + warp;
    if (h >= Hq) return;
    const int t = blockIdx.x;
    if (t >= T) return;
    const int group = Hq / Hkv;
    const int kvh = h / group;
    const int req = token_to_req[t];
    const int d0 = lane * 8;

    const uint4 qv = *reinterpret_cast<const uint4*>(
        q + ((long long)t * Hq + h) * D + d0);
    const __half2* q2 = reinterpret_cast<const __half2*>(&qv);
    float qf[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __half22float2(q2[i]);
        qf[2 * i] = f.x;
        qf[2 * i + 1] = f.y;
    }

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float m = -3.0e38f;
    float l = 0.0f;
    const float scale = rsqrtf((float)D);

    // **按可见项数提前退出**（同 int8 档，2026-12-08）：selection 行的有效项在前、
    // 末尾补 -1；旧式跑满 W 会让短上下文付长上下文的价（同族 5.3× 已在 int8 档实测）。
    const int nv = (valid != nullptr) ? valid[t] : W;
    int seen = 0;
    for (int j = 0; j < W && seen < nv; ++j) {
        const int idx = selection[t * W + j];
        if (idx < 0) {
            continue;
        }
        ++seen;
        const int page_idx = idx / page;
        const int off = idx % page;
        const int phys = (req >= 0 && page_idx < max_pages)
                             ? __float2int_rn(block_table[req * max_pages + page_idx])
                             : -1;
        if (phys < 0) {
            continue;
        }
        const long long kb = (((long long)phys * page + off) * Hkv + kvh) * D + d0;

        float kf[8];
        qsa_fp8x8_to_f32(k + kb, kf);
        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            dot = fmaf(qf[i], kf[i], dot);
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            dot += __shfl_down_sync(0xffffffffu, dot, o);
        }
        dot = __shfl_sync(0xffffffffu, dot, 0) * scale;

        const float m_new = fmaxf(m, dot);
        const float resc = __expf(m - m_new);
        const float p = __expf(dot - m_new);
        l = l * resc + p;
        m = m_new;

        float vf[8];
        qsa_fp8x8_to_f32(v + kb, vf);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[i] = acc[i] * resc + p * vf[i];
        }
    }

    const float inv = (valid[t] > 0 && l > 0.0f) ? (1.0f / l) : 0.0f;
    const uint4 gv = *reinterpret_cast<const uint4*>(
        gate + ((long long)t * Hq + h) * D + d0);
    const __half2* g2 = reinterpret_cast<const __half2*>(&gv);
    __half2 o2[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 g = __half22float2(g2[i]);
        const float x = acc[2 * i] * inv;
        const float y = acc[2 * i + 1] * inv;
        o2[i] = __floats2half2_rn(x / (1.0f + __expf(-g.x)),
                                  y / (1.0f + __expf(-g.y)));
    }
    *reinterpret_cast<uint4*>(out + ((long long)t * Hq + h) * D + d0) =
        *reinterpret_cast<const uint4*>(o2);
}

// ============================================================================
// **QSA 稀疏注意力：按 cell 分块 + 跨 chunk 归并**（2026-12-08，自写版）
//
// 动机（实测）：现有 warp 核 decode（T=1/Hq=16/Hkv=2）每个 item 有 5 次依赖
// 全局载入（selection→page→block_table→K→V），grid 只有 O(Hq/8) 个 CTA，
// ~1 µs/item ⇒ 引擎 101 µs/发、8k selection 档 ~1 ms/发。
//
// 本对核的形态（**我们自己的语义，不是任何人的拷贝**）：
//   chunk 核：grid = (ceil(W/CHUNK), Hkv)，block = D 线程（256）
//     · 每 block 只读一次 q（本 kvh 的 G 个 head → smem）与一次页表解析
//     · 一个 K/V cell 的读**供 G 个 head 共用**（G = Hq/Hkv）
//     · 打分：一 warp 一 cell 的 8 维 × lane，warp 内 reduce
//     · 值：整 block 一维一线程（**合并访存** 256 B/ cell），G 个头各一份累加
//     · 输出 part_acc[slot][G][D] + part_m/part_l（log-sum-exp 现场）
//   merge 核：grid = (T, Hq)，block = D
//     · 跨 chunk 取 max / Σ l·e^(m-M) / Σ acc·e^(m-M)，再乘 gate 的 sigmoid
// 全部静态形状（W、n_chunks 由容量定）⇒ **图捕获安全**（无 host 工作）。
// ============================================================================
__device__ __forceinline__ float qsa_fp8_to_f32(unsigned char b) {
    return __half2float(__half(__nv_cvt_fp8_to_halfraw(b, __NV_E4M3)));
}

// KV_MODE: 0 = INT8（kscale/vscale），1 = FP8 E4M3（无 scale）。
template <int KV_MODE>
__device__ __forceinline__ void qsa_load8_cell(const void* k, const __half* kscale,
                                               long long row, int kvh, int Hkv, int D,
                                               int d0, float out[8]) {
    const long long off = (row * Hkv + kvh) * D + d0;
    if constexpr (KV_MODE == 0) {
        qsa_i8x8_to_f32(static_cast<const signed char*>(k) + off, out);
        const float ks = __half2float(kscale[(row * Hkv + kvh) * 8 + (d0 >> 5)]);
#pragma unroll
        for (int i = 0; i < 8; ++i) out[i] *= ks;
    } else {
        qsa_fp8x8_to_f32(static_cast<const unsigned char*>(k) + off, out);
    }
}

template <int KV_MODE>
__device__ __forceinline__ float qsa_load_v_cell(const void* v, const __half* vscale,
                                                 long long row, int kvh, int Hkv, int D, int d) {
    const long long off = (row * Hkv + kvh) * D + d;
    if constexpr (KV_MODE == 0) {
        const float vs = __half2float(vscale[row * Hkv + kvh]);
        return (float)static_cast<const signed char*>(v)[off] * vs;
    } else {
        return qsa_fp8_to_f32(static_cast<const unsigned char*>(v)[off]);
    }
}

__device__ __forceinline__ float qsa_warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float qsa_warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

// G=8 的打包归约：每个 lane 持 8 个 head 的 partial；5 个 butterfly stage 之后，
// 每个 lane 得到 **一个 head** 的全 warp 和。head 由 lane bit4/3/2 选择，
// lane bit1/0 只做同 head 内的 lane 求和。
// 对比：8 个 head 各做一次 warp_sum = 40 次 shuffle；这里 4+2+1+1+1 = 9 次。
// 思路来自 Strata `qsa_decode_attn.cu::reduce12`（MIT），按 G=8 重写。
__device__ __forceinline__ float qsa_reduce8(float p[8], int lane, int* head) {
    float r4[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const bool hi = (lane & 16) != 0;
        const float own = hi ? p[i + 4] : p[i];
        const float other = hi ? p[i] : p[i + 4];
        r4[i] = own + __shfl_xor_sync(0xffffffffu, other, 16);
    }
    float r2[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const bool hi = (lane & 8) != 0;
        const float own = hi ? r4[i + 2] : r4[i];
        const float other = hi ? r4[i] : r4[i + 2];
        r2[i] = own + __shfl_xor_sync(0xffffffffu, other, 8);
    }
    const bool hi4 = (lane & 4) != 0;
    float v = (hi4 ? r2[1] : r2[0]) + __shfl_xor_sync(0xffffffffu, hi4 ? r2[0] : r2[1], 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    *head = ((lane >> 4) & 1) * 4 + ((lane >> 3) & 1) * 2 + ((lane >> 2) & 1);
    return v;
}

// 一个 cell 的 8 个 head 分数。`valid=false` 写 -inf 掩掉。
__device__ __forceinline__ void qsa_score_cell(const float kf[8], const float* sq,
                                                   float* sp, int c, bool valid, int lane,
                                                   int G, float scale) {
    if (!valid) {
        for (int h = 0; h < G; ++h) sp[h * 64 + c] = -3.0e38f;
        return;
    }
    float p[8];
    if (G == 8) {
#pragma unroll
        for (int h = 0; h < 8; ++h) {
            const float* qg = sq + (size_t)h * 256 + lane * 8;
            const float4 qa = *reinterpret_cast<const float4*>(qg);
            const float4 qb = *reinterpret_cast<const float4*>(qg + 4);
            p[h] = kf[0] * qa.x + kf[1] * qa.y + kf[2] * qa.z + kf[3] * qa.w +
                   kf[4] * qb.x + kf[5] * qb.y + kf[6] * qb.z + kf[7] * qb.w;
        }
    } else {
#pragma unroll
        for (int h = 0; h < 8; ++h) {
            if (h < G) {
                const float* qg = sq + (size_t)h * 256 + lane * 8;
                float s = 0.0f;
#pragma unroll
                for (int i = 0; i < 8; ++i) s = fmaf(qg[i], kf[i], s);
                p[h] = s;
            } else {
                p[h] = 0.0f;
            }
        }
    }
    int head;
    const float s = qsa_reduce8(p, lane, &head);
    if ((lane & 3) == 0 && head < G) sp[head * 64 + c] = s * scale;
}

// 两个 cell 共用一次 q 的 float4 读取（Strata NC=2 的核心）：q 是 LDS 流量主项。
__device__ __forceinline__ void qsa_score_two(const float kA[8], const float kB[8],
                                                  const float* sq, float* sp,
                                                  int cA, int cB, bool vA, bool vB,
                                                  int lane, int G, float scale) {
    float pA[8], pB[8];
    if (G == 8) {
#pragma unroll
        for (int h = 0; h < 8; ++h) {
            const float* qg = sq + (size_t)h * 256 + lane * 8;
            const float4 qa = *reinterpret_cast<const float4*>(qg);
            const float4 qb = *reinterpret_cast<const float4*>(qg + 4);
            pA[h] = kA[0] * qa.x + kA[1] * qa.y + kA[2] * qa.z + kA[3] * qa.w +
                    kA[4] * qb.x + kA[5] * qb.y + kA[6] * qb.z + kA[7] * qb.w;
            pB[h] = kB[0] * qa.x + kB[1] * qa.y + kB[2] * qa.z + kB[3] * qa.w +
                    kB[4] * qb.x + kB[5] * qb.y + kB[6] * qb.z + kB[7] * qb.w;
        }
    } else {
#pragma unroll
        for (int h = 0; h < 8; ++h) {
            if (h < G) {
                const float* qg = sq + (size_t)h * 256 + lane * 8;
                const float4 qa = *reinterpret_cast<const float4*>(qg);
                const float4 qb = *reinterpret_cast<const float4*>(qg + 4);
                pA[h] = kA[0] * qa.x + kA[1] * qa.y + kA[2] * qa.z + kA[3] * qa.w +
                        kA[4] * qb.x + kA[5] * qb.y + kA[6] * qb.z + kA[7] * qb.w;
                pB[h] = kB[0] * qa.x + kB[1] * qa.y + kB[2] * qa.z + kB[3] * qa.w +
                        kB[4] * qb.x + kB[5] * qb.y + kB[6] * qb.z + kB[7] * qb.w;
            } else {
                pA[h] = 0.0f;
                pB[h] = 0.0f;
            }
        }
    }
    if (vA) {
        int head;
        const float s = qsa_reduce8(pA, lane, &head);
        if ((lane & 3) == 0 && head < G) sp[head * 64 + cA] = s * scale;
    } else if (lane < G) {
        sp[lane * 64 + cA] = -3.0e38f;
    }
    if (vB) {
        int head;
        const float s = qsa_reduce8(pB, lane, &head);
        if ((lane & 3) == 0 && head < G) sp[head * 64 + cB] = s * scale;
    } else if (lane < G) {
        sp[lane * 64 + cB] = -3.0e38f;
    }
}

__device__ __forceinline__ void qsa_fold_cell(float acc[8], const float* w, float v, int G) {
    if (G == 8) {
        const float4 w0 = *reinterpret_cast<const float4*>(w);
        const float4 w1 = *reinterpret_cast<const float4*>(w + 4);
        acc[0] = fmaf(w0.x, v, acc[0]);
        acc[1] = fmaf(w0.y, v, acc[1]);
        acc[2] = fmaf(w0.z, v, acc[2]);
        acc[3] = fmaf(w0.w, v, acc[3]);
        acc[4] = fmaf(w1.x, v, acc[4]);
        acc[5] = fmaf(w1.y, v, acc[5]);
        acc[6] = fmaf(w1.z, v, acc[6]);
        acc[7] = fmaf(w1.w, v, acc[7]);
    } else {
        for (int h = 0; h < G; ++h) acc[h] = fmaf(w[h], v, acc[h]);
    }
}

#ifndef QSA_CELL_CHUNK
#define QSA_CELL_CHUNK 64
#endif

// **F16 KV：按 cell 分块 + 跨 chunk 归并**（2026-12-08）。
// 按 Strata `attn_chunk_kernel_pre75` 的思路重写：
//   - 一 block 64 cells，一次 K/V 读供 G 头；
//   - 每个 warp 一次预取 2 个 cell 的 K，再算分；
//   - G=8 打包归约（9 次 shuffle/8 head，而不是 40 次）；
//   - 概率存 cell-major，value 阶段一次 fold 8 头（float4 读权重）；
//   - value 阶段 4 个 cell 的 V 预取后再 fold。
// 仍只接 T=1 decode；多行由调用方按行发。
template <int KV_MODE>
__device__ __forceinline__ void qsa_attn_chunk_body(
    const __half* __restrict__ q,             // [T,Hq,D]
    const void* __restrict__ k,               // I8 / E4M3 [nb,page,Hkv,D]
    const __half* __restrict__ kscale,        // INT8 only
    const void* __restrict__ v,               // I8 / E4M3
    const __half* __restrict__ vscale,        // INT8 only
    const int* __restrict__ selection,        // [T,W]
    const int* __restrict__ valid,            // [T]
    const float* __restrict__ block_table,    // [req,max_pages]
    const int* __restrict__ token_to_req,     // [T]
    int T, int Hq, int Hkv, int D, int W, int page, int max_pages, int n_chunks,
    float* __restrict__ part) {               // [n_chunks,Hkv,G,D+2]
    if (D != 256 || blockDim.x != (unsigned)D || page <= 0) {
        __trap();
    }
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nwarp = (int)(blockDim.x >> 5);
    const int chunk = (int)blockIdx.x;
    const int kvh = (int)blockIdx.y;
    const int t = (int)blockIdx.z;
    if (chunk >= n_chunks || t >= T) return;
    const int G = Hq / Hkv;
    const int c0 = chunk * QSA_CELL_CHUNK;
    const int req = token_to_req[t];
    const int nv = min(valid[t], W);
    // 空 chunk 快退：merge 会按 m=-3e38 跳过它们。旧行为仍要搬 q、扫 64 个
    // 无效 cell 并写满 G*(D+2) 的 part（短 ctx 时 ~3/4 的 chunk 是空的）。
    if (c0 >= nv) {
        const long long slot = (((long long)t * n_chunks + chunk) * Hkv + kvh);
        for (int h = (int)threadIdx.x; h < G; h += (int)blockDim.x) {
            part[(slot * G + h) * (D + 2) + D] = -3.0e38f;
            part[(slot * G + h) * (D + 2) + D + 1] = 0.0f;
        }
        return;
    }

    extern __shared__ float smem[];
    float* sq = smem;                          // [G][D] f32；score 后复用为 spt
    float* sp = sq + (size_t)G * D;            // [G][CHUNK] 分数（head-major）
    long long* srow = (long long*)(sp + (size_t)G * QSA_CELL_CHUNK); // [CHUNK]
    float* spt = sq;                           // 概率 [CHUNK][8]，score 后复用 q 的 smem

    for (int i = tid; i < G * D; i += (int)blockDim.x) {
        const int g = i / D, d = i - g * D;
        sq[i] = __half2float(q[((size_t)t * Hq + kvh * G + g) * D + d]);
    }
    if (tid < QSA_CELL_CHUNK) {
        const int c = c0 + tid;
        long long r = -1;
        if (c < nv) {
            const int cell = selection[(size_t)t * W + c];
            if (cell >= 0) {
                const int pg = cell / page;
                const int phys = (req >= 0 && pg < max_pages)
                                     ? __float2int_rn(block_table[(size_t)req * max_pages + pg])
                                     : -1;
                if (phys >= 0) r = (long long)phys * page + (cell % page);
            }
        }
        srow[tid] = r;
    }
    __syncthreads();

    const int n_here = min(QSA_CELL_CHUNK, nv - c0);
    const float scale = rsqrtf((float)D);

    // **4-cell 预取**（2026-12-13 长窗口）：K 的取数是**跨页 gather**（每个 cell
    // 一条 block_table 项 → 随机物理位），单次延迟 ~600cyc；旧版 2 深 = 64 个 cell
    // 要 4 轮「载入→算分」的依赖链，纯延迟界。4 深让 4 个 gather 同时在飞，
    // 轮数 4→2。判据见 `docs/cuda/`：这类核在 smem/带宽都富余时只吃 ILP。
    for (int base = warp; base < QSA_CELL_CHUNK; base += 4 * nwarp) {
        const int cA = base;
        const int cB = base + nwarp;
        const int cC = base + 2 * nwarp;
        const int cD = base + 3 * nwarp;
        const bool vA = cA < n_here;
        const bool vB = cB < QSA_CELL_CHUNK && cB < n_here;
        const bool vC = cC < QSA_CELL_CHUNK && cC < n_here;
        const bool vD = cD < QSA_CELL_CHUNK && cD < n_here;
        const long long rA = vA ? srow[cA] : -1;
        const long long rB = vB ? srow[cB] : -1;
        const long long rC = vC ? srow[cC] : -1;
        const long long rD = vD ? srow[cD] : -1;
        float kA[8], kB[8], kC[8], kD[8];
        // 四个 gather **先全部发出**，再进算分（顺序写在这里，别让编译器插进去）
        if (rA >= 0) qsa_load8_cell<KV_MODE>(k, kscale, rA, kvh, Hkv, D, lane * 8, kA);
        if (rB >= 0) qsa_load8_cell<KV_MODE>(k, kscale, rB, kvh, Hkv, D, lane * 8, kB);
        if (rC >= 0) qsa_load8_cell<KV_MODE>(k, kscale, rC, kvh, Hkv, D, lane * 8, kC);
        if (rD >= 0) qsa_load8_cell<KV_MODE>(k, kscale, rD, kvh, Hkv, D, lane * 8, kD);
        if (cB < QSA_CELL_CHUNK) {
            qsa_score_two(kA, kB, sq, sp, cA, cB, vA && rA >= 0, vB && rB >= 0, lane, G, scale);
        } else {
            qsa_score_cell(kA, sq, sp, cA, vA && rA >= 0, lane, G, scale);
        }
        if (cD < QSA_CELL_CHUNK) {
            qsa_score_two(kC, kD, sq, sp, cC, cD, vC && rC >= 0, vD && rD >= 0, lane, G, scale);
        } else if (cC < QSA_CELL_CHUNK) {
            qsa_score_cell(kC, sq, sp, cC, vC && rC >= 0, lane, G, scale);
        }
    }
    __syncthreads();

    // head 的 chunk max / exp-sum；概率写回 cell-major。
    for (int h = warp; h < G; h += nwarp) {
        const float a = sp[h * QSA_CELL_CHUNK + lane];
        const float b = (QSA_CELL_CHUNK > 32) ? sp[h * QSA_CELL_CHUNK + lane + 32] : -3.0e38f;
        const float m = qsa_warp_max(fmaxf(a, b));
        const float ea = (lane < n_here && srow[lane] >= 0) ? __expf(a - m) : 0.0f;
        const float eb = (QSA_CELL_CHUNK > 32 && lane + 32 < n_here && srow[lane + 32] >= 0) ? __expf(b - m) : 0.0f;
        spt[lane * 8 + h] = ea;
        if (QSA_CELL_CHUNK > 32) spt[(lane + 32) * 8 + h] = eb;
        const float l = qsa_warp_sum(ea + eb);
        if (lane == 0) {
            const long long slot = (((long long)t * n_chunks + chunk) * Hkv + kvh);
            part[(slot * G + h) * (D + 2) + D] = m;
            part[(slot * G + h) * (D + 2) + D + 1] = l;
        }
    }
    __syncthreads();

    // value：一线程一维，4 个 cell 的 V 先发载入，再 fold 8 头。
    float acc[8];
#pragma unroll
    for (int h = 0; h < 8; ++h) acc[h] = 0.0f;
    int c = 0;
    // **8-cell 预取**（同上：V 也是跨页 gather；旧版 4 深 = 16 轮依赖链）
    for (; c + 8 <= n_here; c += 8) {
        const long long r0 = srow[c], r1 = srow[c + 1], r2 = srow[c + 2], r3 = srow[c + 3];
        const long long r4 = srow[c + 4], r5 = srow[c + 5], r6 = srow[c + 6], r7 = srow[c + 7];
        if ((r0 | r1 | r2 | r3 | r4 | r5 | r6 | r7) < 0) break;
        const float v0 = qsa_load_v_cell<KV_MODE>(v, vscale, r0, kvh, Hkv, D, tid);
        const float v1 = qsa_load_v_cell<KV_MODE>(v, vscale, r1, kvh, Hkv, D, tid);
        const float v2 = qsa_load_v_cell<KV_MODE>(v, vscale, r2, kvh, Hkv, D, tid);
        const float v3 = qsa_load_v_cell<KV_MODE>(v, vscale, r3, kvh, Hkv, D, tid);
        const float v4 = qsa_load_v_cell<KV_MODE>(v, vscale, r4, kvh, Hkv, D, tid);
        const float v5 = qsa_load_v_cell<KV_MODE>(v, vscale, r5, kvh, Hkv, D, tid);
        const float v6 = qsa_load_v_cell<KV_MODE>(v, vscale, r6, kvh, Hkv, D, tid);
        const float v7 = qsa_load_v_cell<KV_MODE>(v, vscale, r7, kvh, Hkv, D, tid);
        qsa_fold_cell(acc, spt + (size_t)c * 8, v0, G);
        qsa_fold_cell(acc, spt + (size_t)(c + 1) * 8, v1, G);
        qsa_fold_cell(acc, spt + (size_t)(c + 2) * 8, v2, G);
        qsa_fold_cell(acc, spt + (size_t)(c + 3) * 8, v3, G);
        qsa_fold_cell(acc, spt + (size_t)(c + 4) * 8, v4, G);
        qsa_fold_cell(acc, spt + (size_t)(c + 5) * 8, v5, G);
        qsa_fold_cell(acc, spt + (size_t)(c + 6) * 8, v6, G);
        qsa_fold_cell(acc, spt + (size_t)(c + 7) * 8, v7, G);
    }
    for (; c + 4 <= n_here; c += 4) {
        const long long r0 = srow[c], r1 = srow[c + 1], r2 = srow[c + 2], r3 = srow[c + 3];
        if ((r0 | r1 | r2 | r3) < 0) break;
        const float v0 = qsa_load_v_cell<KV_MODE>(v, vscale, r0, kvh, Hkv, D, tid);
        const float v1 = qsa_load_v_cell<KV_MODE>(v, vscale, r1, kvh, Hkv, D, tid);
        const float v2 = qsa_load_v_cell<KV_MODE>(v, vscale, r2, kvh, Hkv, D, tid);
        const float v3 = qsa_load_v_cell<KV_MODE>(v, vscale, r3, kvh, Hkv, D, tid);
        qsa_fold_cell(acc, spt + (size_t)c * 8, v0, G);
        qsa_fold_cell(acc, spt + (size_t)(c + 1) * 8, v1, G);
        qsa_fold_cell(acc, spt + (size_t)(c + 2) * 8, v2, G);
        qsa_fold_cell(acc, spt + (size_t)(c + 3) * 8, v3, G);
    }
    for (; c < n_here; ++c) {
        const long long r = srow[c];
        if (r < 0) continue;
        const float vv = qsa_load_v_cell<KV_MODE>(v, vscale, r, kvh, Hkv, D, tid);
        qsa_fold_cell(acc, spt + (size_t)c * 8, vv, G);
    }

    const long long slot = (((long long)t * n_chunks + chunk) * Hkv + kvh);
#pragma unroll
    for (int h = 0; h < 8; ++h) {
        if (h >= G) break;
        part[(slot * G + h) * (D + 2) + tid] = acc[h];
    }
}



extern "C" __global__ __launch_bounds__(256) void owl_qsa_attn_chunk_int8(
    const __half* __restrict__ q, const signed char* __restrict__ k,
    const __half* __restrict__ kscale, const signed char* __restrict__ v,
    const __half* __restrict__ vscale, const int* __restrict__ selection,
    const int* __restrict__ valid, const float* __restrict__ block_table,
    const int* __restrict__ token_to_req, int T, int Hq, int Hkv, int D, int W,
    int page, int max_pages, int n_chunks, float* __restrict__ part) {
    qsa_attn_chunk_body<0>(q, k, kscale, v, vscale, selection, valid, block_table,
                           token_to_req, T, Hq, Hkv, D, W, page, max_pages, n_chunks, part);
}

extern "C" __global__ __launch_bounds__(256) void owl_qsa_attn_chunk_fp8(
    const __half* __restrict__ q, const unsigned char* __restrict__ k,
    const unsigned char* __restrict__ v, const int* __restrict__ selection,
    const int* __restrict__ valid, const float* __restrict__ block_table,
    const int* __restrict__ token_to_req, int T, int Hq, int Hkv, int D, int W,
    int page, int max_pages, int n_chunks, float* __restrict__ part) {
    qsa_attn_chunk_body<1>(q, k, nullptr, v, nullptr, selection, valid, block_table,
                           token_to_req, T, Hq, Hkv, D, W, page, max_pages, n_chunks, part);
}

// `gstride/gof`：gate 可以**不是**紧排的 [T,Hq,D] —— 长窗口一轮的 q_raw 是
// `[T, Hq, 2·D]`（q | gate 逐 head 交错），gate 只需列偏移 D、行跨距 2·D。
// 加这两个标量后本核直读打包缓冲 ⇒ 调用方省掉一发 `narrow_strided`
// （每轮 40 发 ≈ 56 µs）。`gstride == D && goff == 0` 时与旧码**逐位同**。
extern "C" __global__ void owl_qsa_attn_merge_int8(
    const float* __restrict__ part,     // [n_chunks, Hkv, G, D+2]
    const __half* __restrict__ gate,    // 紧排 [T,Hq,D] / 打包 [T,Hq,2D] / 合并投影 [T,n]
    int T, int Hq, int Hkv, int D, int n_chunks, int gstride, int gof,
    // **token 跨距**（2026-12-14 刀 narrow⑦）：`gtok_stride != 0` 时门列读址 =
    // `t·gtok_stride + h·gstride + gof + d`（gate 直读**合并 qkv 输出**，
    // 不必先物化打包 `q_raw`）；`0` = 旧的两级（`(t·Hq+h)·gstride`）。
    int gtok_stride,
    __half* __restrict__ out) {         // [T, Hq, D]
    const int t = (int)blockIdx.x;
    const int h = (int)blockIdx.y;
    const int d = (int)threadIdx.x;
    if (t >= T || h >= Hq || d >= D) return;
    const int G = Hq / Hkv;
    const int kvh = h / G;
    const int g = h - kvh * G;
    float mx = -3.0e38f;
    for (int c = 0; c < n_chunks; ++c) {
        const long long slot = (((long long)t * n_chunks + c) * Hkv + kvh);
        mx = fmaxf(mx, part[(slot * G + g) * (D + 2) + D]);
    }
    float l = 0.0f, a = 0.0f;
    for (int c = 0; c < n_chunks; ++c) {
        const long long slot = (((long long)t * n_chunks + c) * Hkv + kvh);
        const long long base = (slot * G + g) * (D + 2);
        const float mc = part[base + D];
        // 空 chunk：m=-3e38/l=0。mx>-3e38 时 e 下溢为 0，贡献恒 0；全空时
        // 输出恒 0。跳过可省掉空 chunk 的 D 维 part 读（不初始化 part[d]）。
        if (mc <= -3.0e38f) continue;
        const float e = __expf(mc - mx);
        l += part[base + D + 1] * e;
        a = fmaf(part[base + d], e, a);
    }
    const float inv = (l > 0.0f) ? (1.0f / l) : 0.0f;
    const long long gbase = (gtok_stride != 0)
        ? (long long)t * gtok_stride + (long long)h * gstride + gof
        : (long long)(t * Hq + h) * gstride + gof;
    const float gt = __half2float(gate[(size_t)gbase + d]);
    const float y = a * inv / (1.0f + __expf(-gt));
    out[((size_t)t * Hq + h) * D + d] = __float2half(y);
}
