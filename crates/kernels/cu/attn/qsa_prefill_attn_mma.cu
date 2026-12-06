// ============================================================================
// owl 基础算子族 —— **QSA int8 稀疏注意力 · prefill 张量核版**（2026-12-09）
//
// 语义与 `owl_qsa_sparse_attention_paged_warp_int8` 的 prefill 臂相同：
//   out[t,h,:] = sigmoid(gate[t,h,:]) · Σ_j p[h,j]·v[j,:] / Σ_j p[h,j],
//   p[h,j] = exp2(scale·log2e · Σ_d q[t,h,d]·k[j,d])
// j 取 selection[t] 的有效项；k 为 int8 池（per-(row, 8 组) 缩放），v 为 int8
// 池（per-(row, kv 头) 缩放，折进 p）。
//
// ## 为什么另起一核（§24 定谳）
// 旧核「一 warp 一头、每 lane 8 维 + 5 次 shuffle 归约」经 ncu 定谳为**纯指令
// 吞吐受限**（Compute 76.6% / DRAM 0.7% / 每 item 每 warp ~40 条）。本核把
// score 与 PV 都搬到 `mma.m16n8k16`：
//   每 16 项瓦片 = score 32 条 mma（8 warp 分 4 个 kvh×k-四等分，无冗余）
//                + PV   64 条 mma（2 个 kvh × 8 warp 分 32 维）
//   ⇒ 每项 ~6 条 mma（旧核 ~320 条指令）。
//
// ## 两处必须踩准的点
//  1. **K 先反量化进 smem**（`s_kd[item][dim]` f16，per-32 组 scale 已贴）：
//     mma 只在 k 维上加和，组 scale 必须进 mma 之前乘上。
//  2. **V 转置存 smem**（`s_vt[dim][item]`）：PV 的 B 是 (k=item, n=dim)，
//     同一 lane 的两个 half 必须是**同 dim 的相邻 item** ⇒ 必须转置。
//  3. **两个 kv 头分两遍**：生产 Hq=16/Hkv=2（G=8）⇒ head 0..7 用 kvh=0、
//     8..15 用 kvh=1，而一次 mma 的 16 行共用同一份 B ⇒ score/PV 各跑两遍，
//     各只保留 C 的一半（C 的 `c[0..1]` = row g、`c[2..3]` = row g+8）。
//  4. C 的输出列由 `t4` 定、B 的行由 `g` 定 —— 两者**不是**同一个指标。
// ============================================================================

#include <cuda_fp16.h>

#define QP_BT 16                 // 每瓦片 item 数（PV 的 k 维正好 16）
#define QP_HQ 16                 // 头数（M 维）
#define QP_D 256                 // head_dim
#define QP_THREADS 256
#define QP_KVH 2
#define QP_G (QP_HQ / QP_KVH)    // 8
#define QP_KSTEP 16
#define QP_NT 4                  // 每 warp 4 个 n8 瓦片 = 32 维
#define QP_VT_PAD 2              // s_vt 行填充（8 时 48 B 步长 ⇒ 多路 bank 冲突）
#define QP_BT_STAGE 512          // 页表暂存页数（ctx 8k ⇒ 256 页；超出回退全局读）

__device__ __forceinline__ unsigned qp_ld32(const __half* p) {
    return *reinterpret_cast<const unsigned*>(p);
}

extern "C" __global__ void __launch_bounds__(QP_THREADS) owl_qsa_prefill_attn_int8_mma_f16(
    const __half* __restrict__ q,            // [T, Hq, D]
    const signed char* __restrict__ k,       // [nb, page, Hkv, D]
    const __half* __restrict__ kscale,       // [nb, page, Hkv, 8]
    const signed char* __restrict__ v,
    const __half* __restrict__ vscale,       // [nb, page, Hkv]
    const __half* __restrict__ gate,         // [T, Hq, D]
    const int* __restrict__ selection,       // [T, W]
    const int* __restrict__ valid,           // [T]
    const float* __restrict__ block_table,
    const int* __restrict__ token_to_req,
    const int* __restrict__ dep,             // 不解引用
    int T, int Hq, int Hkv, int D, int W,
    int page, int max_pages,
    __half* __restrict__ out) {              // [T, Hq, D]
    if (Hq != QP_HQ || Hkv != QP_KVH || D != QP_D) {
        __trap();   // 结构契约（模型侧按同款谓词分派到旧核）
    }
    const int t = (int)blockIdx.x;
    if (t >= T) return;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g = lane >> 2;    // A 的行 / B 的 n
    const int t4 = lane & 3;    // k 偏移 / C 的列对
    const int req = token_to_req[t];
    const float rscale = rsqrtf((float)D) * 1.4426950408889634f;  // log2 单位

    __shared__ __half s_q[QP_HQ][QP_D];
    __shared__ __half s_kd[QP_BT][QP_D];
    __shared__ __half s_vt[QP_D][QP_BT + QP_VT_PAD];
    __shared__ float s_sc[4][QP_HQ][QP_BT];   // k 四等分的部分分
    __shared__ float s_m[QP_HQ], s_l[QP_HQ], s_resc[QP_HQ];
    __shared__ __half s_p[QP_HQ][QP_BT + QP_VT_PAD];
    __shared__ float s_bt[QP_BT_STAGE];
    __shared__ int s_row[QP_BT];

    const int bt_stage = (max_pages < QP_BT_STAGE) ? max_pages : QP_BT_STAGE;
    const int nv_tok = (valid != nullptr) ? valid[t] : W;
    const int j1 = (nv_tok < W) ? nv_tok : W;

    for (int i = tid; i < bt_stage; i += QP_THREADS) {
        s_bt[i] = block_table[(long long)req * max_pages + i];
    }
    for (int i = tid; i < QP_HQ * QP_D; i += QP_THREADS) {
        s_q[i / QP_D][i % QP_D] = q[((long long)t * Hq) * D + i];
    }
    if (tid < QP_HQ) {
        s_m[tid] = -3.0e38f;
        s_l[tid] = 0.0f;
    }
    float acc[QP_NT][4] = {};
    __syncthreads();

    for (int j0 = 0; j0 < j1; j0 += QP_BT) {
        // ③ 解析本瓦片 16 项的物理行
        if (tid < QP_BT) {
            const int jj = j0 + tid;
            int row = -1;
            if (jj < j1) {
                const int idx = selection[(long long)t * W + jj];
                if (idx >= 0) {
                    const int pi = idx / page;
                    if (req >= 0 && pi < max_pages) {
                        const float ph = (pi < bt_stage)
                                             ? s_bt[pi]
                                             : block_table[(long long)req * max_pages + pi];
                        const int phys = __float2int_rn(ph);
                        if (phys >= 0) row = phys * page + (idx % page);
                    }
                }
            }
            s_row[tid] = row;
        }
        __syncthreads();

        for (int pass = 0; pass < QP_KVH; ++pass) {
            // ④ K/V 反量化（K 带组 scale；V 转置；无效项填 0）
            for (int i = tid; i < QP_BT * QP_D; i += QP_THREADS) {
                const int item = i / QP_D;
                const int d = i % QP_D;
                const int row = s_row[item];
                if (row >= 0) {
                    const long long base = ((long long)row * QP_KVH + pass) * QP_D;
                    const float ks = __half2float(
                        kscale[((long long)row * QP_KVH + pass) * 8 + (d >> 5)]);
                    s_kd[item][d] = __float2half((float)k[base + d] * ks);
                    s_vt[d][item] = __float2half((float)v[base + d]);
                } else {
                    s_kd[item][d] = __float2half(0.0f);
                    s_vt[d][item] = __float2half(0.0f);
                }
            }
            __syncthreads();

            // ⑤ score：warp 0..3 各算 k 四等分（64 维 = 4 个 k-step）× 2 个 n8 瓦片
            if (warp < 4) {
                float c[2][4] = {};
                const int kbase = warp * 64;
#pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const int kk = kbase + ks * QP_KSTEP;
                    const unsigned a0 = qp_ld32(&s_q[g][kk + 2 * t4]);
                    const unsigned a1 = qp_ld32(&s_q[g + 8][kk + 2 * t4]);
                    const unsigned a2 = qp_ld32(&s_q[g][kk + 2 * t4 + 8]);
                    const unsigned a3 = qp_ld32(&s_q[g + 8][kk + 2 * t4 + 8]);
#pragma unroll
                    for (int nt = 0; nt < 2; ++nt) {
                        const unsigned b0 = qp_ld32(&s_kd[nt * 8 + g][kk + 2 * t4]);
                        const unsigned b1 = qp_ld32(&s_kd[nt * 8 + g][kk + 2 * t4 + 8]);
                        asm volatile(
                            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                            : "+f"(c[nt][0]), "+f"(c[nt][1]), "+f"(c[nt][2]), "+f"(c[nt][3])
                            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                    }
                }
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    s_sc[warp][g][nt * 8 + 2 * t4] = c[nt][0];
                    s_sc[warp][g][nt * 8 + 2 * t4 + 1] = c[nt][1];
                    s_sc[warp][g + 8][nt * 8 + 2 * t4] = c[nt][2];
                    s_sc[warp][g + 8][nt * 8 + 2 * t4 + 1] = c[nt][3];
                }
            }
            __syncthreads();

            // ⑥ 归约 4 份 + **全 256 线程并行**的 online softmax
            //    （2026-12-09：原实现只让 16 个线程串行扫 16 项，240 线程旁观
            //     ⇒ ncu 显示 issue 仅 22.5%、warp cycles/instr 16；这是本核
            //     最大的串行点。现按 (head = tid/16, item = tid%16) 铺开，
            //     组内 16 lane 用 4 次 xor-8/4/2/1 做 max 与 sum 归约。）
            if ((tid / QP_BT) >= pass * QP_G && (tid / QP_BT) < (pass + 1) * QP_G) {
                // ⚠️ 只有本 pass 的 8 个头才更新 m/l（另一 kv 头的分数是垃圾）；
                // 组内 16 lane 同头 ⇒ 该 guard 对组是**一致**的，shuffle 安全。
                const int h = tid / QP_BT;
                const int jj = tid % QP_BT;
                float s = 0.0f;
#pragma unroll
                for (int wq = 0; wq < 4; ++wq) {
                    s += s_sc[wq][h][jj];
                }
                const bool live = (jj + j0) < j1 && s_row[jj] >= 0;
                const float x = live ? (s * rscale) : -3.0e38f;
                // 组内（同 head 的 16 个 lane）最大值
                float mx_l = x;
#pragma unroll
                for (int o = 8; o > 0; o >>= 1) {
                    mx_l = fmaxf(mx_l, __shfl_xor_sync(0xffffffffu, mx_l, o));
                }
                const float mx = fmaxf(s_m[h], mx_l);
                const float resc = exp2f(s_m[h] - mx);
                const float p = exp2f(x - mx);
                float pl = p;
#pragma unroll
                for (int o = 8; o > 0; o >>= 1) {
                    pl += __shfl_xor_sync(0xffffffffu, pl, o);
                }
                const int row = s_row[jj];
                const float vs = (row >= 0)
                                     ? __half2float(vscale[(long long)row * QP_KVH + pass])
                                     : 0.0f;
                s_p[h][jj] = __float2half(p * vs);
                if (jj == 0) {
                    s_l[h] = s_l[h] * resc + pl;
                    s_m[h] = mx;
                    s_resc[h] = resc;
                }
            }
            __syncthreads();

            // ⑦ PV：每 warp 32 维（4 个 n8），A = P[h][16 项]
            {
                const unsigned a0 = qp_ld32(&s_p[g][2 * t4]);
                const unsigned a1 = qp_ld32(&s_p[g + 8][2 * t4]);
                const unsigned a2 = qp_ld32(&s_p[g][2 * t4 + 8]);
                const unsigned a3 = qp_ld32(&s_p[g + 8][2 * t4 + 8]);
                const float resc = (pass == 0) ? s_resc[g] : s_resc[g + 8];
                if (pass == 0) {
#pragma unroll
                    for (int nt = 0; nt < QP_NT; ++nt) {
                        acc[nt][0] *= resc;
                        acc[nt][1] *= resc;
                    }
                } else {
#pragma unroll
                    for (int nt = 0; nt < QP_NT; ++nt) {
                        acc[nt][2] *= resc;
                        acc[nt][3] *= resc;
                    }
                }
#pragma unroll
                for (int nt = 0; nt < QP_NT; ++nt) {
                    const int dcol = warp * 32 + nt * 8;
                    const unsigned b0 = qp_ld32(&s_vt[dcol + g][2 * t4]);
                    const unsigned b1 = qp_ld32(&s_vt[dcol + g][2 * t4 + 8]);
                    float c[4] = {};
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                    if (pass == 0) {
                        acc[nt][0] += c[0];
                        acc[nt][1] += c[1];
                    } else {
                        acc[nt][2] += c[2];
                        acc[nt][3] += c[3];
                    }
                }
            }
            __syncthreads();
        }
    }

    // ⑧ 收尾：除分母 + gate（head g 来自 pass0 的 c[0..1]，head g+8 来自 pass1）
    {
        const float inv_g = (s_l[g] > 0.0f) ? (1.0f / s_l[g]) : 0.0f;
        const float inv_g8 = (s_l[g + 8] > 0.0f) ? (1.0f / s_l[g + 8]) : 0.0f;
        const long long obase = (long long)t * Hq * D;
#pragma unroll
        for (int nt = 0; nt < QP_NT; ++nt) {
            const int dcol = warp * 32 + nt * 8 + 2 * t4;
            const __half* gp0 = gate + obase + (long long)g * D + dcol;
            const __half* gp1 = gate + obase + (long long)(g + 8) * D + dcol;
            out[obase + (long long)g * D + dcol] =
                __float2half((acc[nt][0] * inv_g) / (1.0f + expf(-__half2float(gp0[0]))));
            out[obase + (long long)g * D + dcol + 1] =
                __float2half((acc[nt][1] * inv_g) / (1.0f + expf(-__half2float(gp0[1]))));
            out[obase + (long long)(g + 8) * D + dcol] =
                __float2half((acc[nt][2] * inv_g8) / (1.0f + expf(-__half2float(gp1[0]))));
            out[obase + (long long)(g + 8) * D + dcol + 1] =
                __float2half((acc[nt][3] * inv_g8) / (1.0f + expf(-__half2float(gp1[1]))));
        }
    }
}
