// ============================================================================
// owl 基础算子族 —— **QSA int8 稀疏注意力 · prefill 张量核版（s8 档）**（2026-12-09）
//
// 与 `qsa_prefill_attn_mma.cu`（f16 档）**同语义、同 ABI**，差别只在 score 段：
//   f16 档：K 反量化成 f16（每 item 每 pass 512 个值要「读→转 f32→乘组 scale→
//           转 f16→写 smem」）⇒ ncu 显示反量化是剩余成本的大头（mma 只 6 条/item）。
//   **s8 档**：`mma.m16n8k32.s32.s8.s8.s32` 的 **k32 正好等于 K 的一个缩放组**
//           ⇒ K 以 **int8 原样**进 smem（staging 只是拷贝，省 4×），
//           组 scale 在 **每次 mma 之后按 C 的输出列**乘进 f32 累加器
//           （`ks[item][group]`，item = C 的列 ⇒ 由 t4 定 —— 与 A8 专家核同款
//           陷阱：**绝不能按 B 的行号取尺度**）。
//   Q 必须量化成 int8（per-(token, head) absmax）：这是本档**唯一的数值改动**，
//   由 probe（判据 3e-3）+ 金标门把守。V 侧仍走 f16（PV 的 A=P 是 f16 软概率）。
//
// 结构（沿用 f16 档）：
//   CTA = 1 token / 256 线程 / 每瓦片 16 个 item；两个 kv 头分两遍（C 的一半各用）；
//   score 由 warp 0..3 分 2 个 32 维组各算一份（warp w → 组 2w, 2w+1）；
//   PV 由 8 个 warp 分 32 维；V 反量化并**转置**进 `s_vt[dim][item]`。
// ============================================================================

#include <cuda_fp16.h>

#define QS_BT 16                 // 每瓦片 item 数
#define QS_HQ 16                 // 头数（M 维）
#define QS_D 256                 // head_dim
#define QS_THREADS 256
#define QS_KVH 2
#define QS_G (QS_HQ / QS_KVH)    // 8
#define QS_NT 4                  // 每 warp 4 个 n8 瓦片 = 32 维
#define QS_VT_PAD 2
#define QS_BT_STAGE 256       // 页表暂存：512→256 = smem −1 KB，正好让 4 CTA/SM 装下
                              //（旧 24.96+1.02 KB × 4 = 103.9 > 102.4 ⇒ 只 3 CTA；
                              //  新 23.96+1.02 = 24.98 ⇒ 4 CTA = 32 warp/SM，
                              //  本核是延迟受限（no-eligible 64%），多一层隐藏最值钱）

__device__ __forceinline__ unsigned qs_ld32(const __half* p) {
    return *reinterpret_cast<const unsigned*>(p);
}
__device__ __forceinline__ unsigned qs_ld32c(const signed char* p) {
    return *reinterpret_cast<const unsigned*>(p);
}

extern "C" __global__ void __launch_bounds__(QS_THREADS) owl_qsa_prefill_attn_int8_mma_s8_f16(
    const __half* __restrict__ q,            // [T, Hq, D]
    const signed char* __restrict__ k,       // [nb, page, Hkv, D]
    const __half* __restrict__ kscale,       // [nb, page, Hkv, 8]
    const signed char* __restrict__ v,
    const __half* __restrict__ vscale,       // [nb, page, Hkv]
    const __half* __restrict__ gate,         // [T, Hq, D]
    const int* __restrict__ selection,
    const int* __restrict__ valid,
    const float* __restrict__ block_table,
    const int* __restrict__ token_to_req,
    const int* __restrict__ dep,             // 不解引用
    int T, int Hq, int Hkv, int D, int W,
    int page, int max_pages,
    __half* __restrict__ out) {
    if (Hq != QS_HQ || Hkv != QS_KVH || D != QS_D) {
        __trap();
    }
    const int t = (int)blockIdx.x;
    if (t >= T) return;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g = lane >> 2;
    const int t4 = lane & 3;
    const int req = token_to_req[t];
    // log2 单位；int32 累加器要乘的 1/sqrt(D) 也提前并进来
    const float rscale = rsqrtf((float)D) * 1.4426950408889634f;

    __shared__ signed char s_q8[QS_HQ][QS_D];      // Q 量化（int8）
    __shared__ float s_qs[QS_HQ];                  // per-head 量化尺度（f32）
    __shared__ signed char s_k8[QS_BT][QS_D];      // K **int8 原样**
    __shared__ float s_ks[QS_BT][8];               // 本瓦片的组 scale（已按 pass 选头）
    __shared__ __half s_vt[QS_D][QS_BT + QS_VT_PAD];
    __shared__ float s_sc[4][QS_HQ][QS_BT];
    __shared__ float s_m[QS_HQ], s_l[QS_HQ], s_resc[QS_HQ];
    __shared__ __half s_p[QS_HQ][QS_BT + QS_VT_PAD];
    __shared__ float s_bt[QS_BT_STAGE];
    __shared__ int s_row[QS_BT];

    const int bt_stage = (max_pages < QS_BT_STAGE) ? max_pages : QS_BT_STAGE;
    const int nv_tok = (valid != nullptr) ? valid[t] : W;
    const int j1 = (nv_tok < W) ? nv_tok : W;

    for (int i = tid; i < bt_stage; i += QS_THREADS) {
        s_bt[i] = block_table[(long long)req * max_pages + i];
    }
    // ① Q 量化（per-head absmax/127）。每 token 只做一次，摊到 64 个瓦片可忽略。
    {
        const int h = tid / 16;                  // 16 个线程一头
        const int seg = tid % 16;                // 每线程 16 个值
        float amax = 0.0f;
        const __half* qh = q + ((long long)t * Hq + h) * D;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            amax = fmaxf(amax, fabsf(__half2float(qh[seg * 16 + i])));
        }
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        }
        const float qs = fmaxf(amax / 127.0f, 1e-8f);
        const float inv = 1.0f / qs;
        if (seg == 0) s_qs[h] = qs;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int d = seg * 16 + i;
            s_q8[h][d] = (signed char)__float2int_rn(__half2float(qh[d]) * inv);
        }
    }
    if (tid < QS_HQ) {
        s_m[tid] = -3.0e38f;
        s_l[tid] = 0.0f;
    }
    float acc[QS_NT][4] = {};
    __syncthreads();

    for (int j0 = 0; j0 < j1; j0 += QS_BT) {
        // ② 解析本瓦片 16 项的物理行
        if (tid < QS_BT) {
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

        for (int pass = 0; pass < QS_KVH; ++pass) {
            // ③ K **int8 直接拷贝**（含组 scale 进 smem）；V 反量化 + 转置
            // K：纯搬运 ⇒ 16 B/线程（int4）；d 与池行都是 256 对齐，无越界/对齐风险。
            // V：**保持逐元素**（转置写的 bank 序要「同一 warp 内 d 连续」，
            //    改成 16 B/线程会把 16 字节写分散到 2 个 bank ⇒ 8 路冲突）。
            for (int i = tid * 16; i < QS_BT * QS_D; i += QS_THREADS * 16) {
                const int item = i / QS_D;
                const int d = i % QS_D;
                const int row = s_row[item];
                int4* dst = reinterpret_cast<int4*>(&s_k8[item][d]);
                if (row >= 0) {
                    const long long base = ((long long)row * QS_KVH + pass) * QS_D;
                    *dst = *reinterpret_cast<const int4*>(k + base + d);
                } else {
                    *dst = make_int4(0, 0, 0, 0);
                }
            }
            for (int i = tid; i < QS_BT * QS_D; i += QS_THREADS) {
                const int item = i / QS_D;
                const int d = i % QS_D;
                const int row = s_row[item];
                s_vt[d][item] = (row >= 0)
                                    ? __float2half((float)v[((long long)row * QS_KVH + pass) * QS_D + d])
                                    : __float2half(0.0f);
            }
            if (tid < QS_BT * 8) {
                const int item = tid / 8;
                const int gg = tid % 8;
                const int row = s_row[item];
                s_ks[item][gg] = (row >= 0)
                                     ? __half2float(kscale[((long long)row * QS_KVH + pass) * 8 + gg])
                                     : 0.0f;
            }
            __syncthreads();

            // ④ score：warp 0..3 各吃 **2 个 32 维组**（k32 = 一个缩放组）
            if (warp < 4) {
                float c4[2][4] = {};             // 每个 n8 瓦片一个 f32 累加器
                const int gbase = warp * 2;
#pragma unroll
                for (int gi = 0; gi < 2; ++gi) {
                    const int gg = gbase + gi;
                    const int kk = gg * 32;
                    const unsigned a0 = qs_ld32c(&s_q8[g][kk + t4 * 4]);
                    const unsigned a1 = qs_ld32c(&s_q8[g + 8][kk + t4 * 4]);
                    const unsigned a2 = qs_ld32c(&s_q8[g][kk + 16 + t4 * 4]);
                    const unsigned a3 = qs_ld32c(&s_q8[g + 8][kk + 16 + t4 * 4]);
#pragma unroll
                    for (int nt = 0; nt < 2; ++nt) {
                        const int item0 = nt * 8 + 2 * t4;   // C 的列 = item
                        const unsigned b0 = qs_ld32c(&s_k8[nt * 8 + g][kk + t4 * 4]);
                        const unsigned b1 = qs_ld32c(&s_k8[nt * 8 + g][kk + 16 + t4 * 4]);
                        int ci[4] = {0, 0, 0, 0};
                        asm volatile(
                            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                            : "+r"(ci[0]), "+r"(ci[1]), "+r"(ci[2]), "+r"(ci[3])
                            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                        // ⚠️ 组 scale 按 **C 的输出列**（item）取，不是 B 的行
                        const float e0 = s_ks[item0][gg];
                        const float e1 = s_ks[item0 + 1][gg];
                        c4[nt][0] += e0 * (float)ci[0];
                        c4[nt][1] += e1 * (float)ci[1];
                        c4[nt][2] += e0 * (float)ci[2];
                        c4[nt][3] += e1 * (float)ci[3];
                    }
                }
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    s_sc[warp][g][nt * 8 + 2 * t4] = c4[nt][0];
                    s_sc[warp][g][nt * 8 + 2 * t4 + 1] = c4[nt][1];
                    s_sc[warp][g + 8][nt * 8 + 2 * t4] = c4[nt][2];
                    s_sc[warp][g + 8][nt * 8 + 2 * t4 + 1] = c4[nt][3];
                }
            }
            __syncthreads();

            // ⑤ 归约 + 全 256 线程 online softmax（Q 的 per-head 尺度在这里乘）
            if ((tid / QS_BT) >= pass * QS_G && (tid / QS_BT) < (pass + 1) * QS_G) {
                const int h = tid / QS_BT;
                const int jj = tid % QS_BT;
                float s = 0.0f;
#pragma unroll
                for (int wq = 0; wq < 4; ++wq) {
                    s += s_sc[wq][h][jj];
                }
                s *= (s_qs[h] * rscale);
                const bool live = (jj + j0) < j1 && s_row[jj] >= 0;
                const float x = live ? s : -3.0e38f;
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
                                     ? __half2float(vscale[(long long)row * QS_KVH + pass])
                                     : 0.0f;
                s_p[h][jj] = __float2half(p * vs);
                if (jj == 0) {
                    s_l[h] = s_l[h] * resc + pl;
                    s_m[h] = mx;
                    s_resc[h] = resc;
                }
            }
            __syncthreads();

            // ⑥ PV（f16 mma，与 f16 档同）
            {
                const unsigned a0 = qs_ld32(&s_p[g][2 * t4]);
                const unsigned a1 = qs_ld32(&s_p[g + 8][2 * t4]);
                const unsigned a2 = qs_ld32(&s_p[g][2 * t4 + 8]);
                const unsigned a3 = qs_ld32(&s_p[g + 8][2 * t4 + 8]);
                const float resc = (pass == 0) ? s_resc[g] : s_resc[g + 8];
                if (pass == 0) {
#pragma unroll
                    for (int nt = 0; nt < QS_NT; ++nt) {
                        acc[nt][0] *= resc;
                        acc[nt][1] *= resc;
                    }
                } else {
#pragma unroll
                    for (int nt = 0; nt < QS_NT; ++nt) {
                        acc[nt][2] *= resc;
                        acc[nt][3] *= resc;
                    }
                }
#pragma unroll
                for (int nt = 0; nt < QS_NT; ++nt) {
                    const int dcol = warp * 32 + nt * 8;
                    const unsigned b0 = qs_ld32(&s_vt[dcol + g][2 * t4]);
                    const unsigned b1 = qs_ld32(&s_vt[dcol + g][2 * t4 + 8]);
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

    // ⑦ 收尾：除分母 + gate
    {
        const float inv_g = (s_l[g] > 0.0f) ? (1.0f / s_l[g]) : 0.0f;
        const float inv_g8 = (s_l[g + 8] > 0.0f) ? (1.0f / s_l[g + 8]) : 0.0f;
        const long long obase = (long long)t * Hq * D;
#pragma unroll
        for (int nt = 0; nt < QS_NT; ++nt) {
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
