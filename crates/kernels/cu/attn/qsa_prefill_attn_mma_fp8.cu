// ============================================================================
// owl 基础算子族 —— **QSA fp8 稀疏注意力 · prefill 张量核版**（2026-12-13 W4）
//
// 与 `qsa_prefill_attn_mma.cu`（int8 档）**同体**：score/PV 都走 `mma.m16n8k16`，
// 区别只在 K/V 的读入：
//   * int8 档：`s_kd = k[..] * kscale(per-32 组)`、`s_vt = v[..] * vscale(per-row)`
//   * **fp8 档（本文件）**：池叶是 e4m3 裸字节、**无 scale** ⇒ 读入即
//     `__nv_cvt_fp8_to_halfraw(.., __NV_E4M3)` 转 half，scale 恒 1。
//
// 动机（nsys，2026-12-13）：2048-token prefill 设备账里
// `owl_qsa_sparse_attention_paged_warp_fp8` = **167.6 ms（24.2%）**，已成头号；
// 同机 int8 档换 mma 曾拿到 1.38×（f16）/1.70×（s8），fp8 档此前没有 mma 版。
//
// 语义（与 warp 档逐字一致）：
//   out[t,h,:] = sigmoid(gate[t,h,:]) · Σ_j p[h,j]·v[j,:] / Σ_j p[h,j],
//   p[h,j] = exp2(scale·log2e · Σ_d q[t,h,d]·k[j,d])
//
// ABI 差异：本核**没有** kscale/vscale 两个参数（fp8 池不带 scale 平面）。
//
// **W13（2026-12-13）bank 冲突清算**：ncu 判据 = shared load 4.5 路 / store 6.7 路
// 冲突（各占 ~78% wavefront）、tensor 管道只占 0.6% 指令（ALU 56% + CBU 18%）
// ⇒ 本核是「指令流 + 延迟」受限。改法：
//   ① V 改自然布局 `[item][d]` + `ldmatrix.trans` 出 PV 的 B 片（删 s_vt 转置写）；
//   ② 删 `s_bt` 页表暂存；③ s_sc 只存本 pass 的 8 头；④ 收尾 out/gate 4 B 打包写。
// 结果：生产设备账 92.19 → 38.03 ms（−59%）；台子 T=512/W1024 1126 → 991 µs。
// ============================================================================
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#define QP_BT 16                 // 每瓦片 item 数（PV 的 k 维正好 16）
#define QP_HQ 16                 // 头数（M 维）
#define QP_D 256                 // head_dim
#define QP_THREADS 256
#define QP_KVH 2
#define QP_G (QP_HQ / QP_KVH)    // 8
#define QP_KSTEP 16
#define QP_NT 4                  // 每 warp 4 个 n8 瓦片 = 32 维
#define QP_VT_PAD 2              // s_vt 行填充（8 时 48 B 步长 ⇒ 多路 bank 冲突）
#define QP_D_PAD 8               // s_q/s_kd 行填充（见 W13 注释：0 ⇒ 8 路 bank 冲突）
#define QP_SPLIT 4               // score 的 k 切分数（= 参与 score 的 warp 数；8 = 用满全 CTA）

__device__ __forceinline__ unsigned qp_ld32(const __half* p) {
    return *reinterpret_cast<const unsigned*>(p);
}

extern "C" __global__ void __launch_bounds__(QP_THREADS) owl_qsa_prefill_attn_fp8_mma_f16(
    const __half* __restrict__ q,            // [T, Hq, D]
    const unsigned char* __restrict__ k,     // e4m3 裸字节 [nb, page, Hkv, D]
    const unsigned char* __restrict__ v,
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

    // **行填充 = 8 halfs（2026-12-13 W13）**：无填充时行距 256 halfs = 128 words
    // ≡ 0 (mod 32) ⇒ score 的 A/B 读取里 8 个 `g`（lane/4）落在**同一组 bank**
    // = 8 路冲突（ncu：shared load 平均 4.5 路、占 77.8% wavefront）。
    // 填充到 264 halfs = 132 words ≡ 4 (mod 32) ⇒ bank = 4g + t4 覆盖全部 32 个。
    __shared__ __half s_q[QP_HQ][QP_D + QP_D_PAD];
    __shared__ __half s_kd[QP_BT][QP_D + QP_D_PAD];
    __shared__ __half s_v[QP_BT][QP_D + QP_D_PAD];   // V **自然布局**（PV 用 ldmatrix.trans 取 B 片）
    __shared__ float s_sc[QP_SPLIT][QP_G][QP_BT + 2];   // k 切分的部分分（**只存本 pass 的 8 头**）
    __shared__ float s_m[QP_HQ], s_l[QP_HQ], s_resc[QP_HQ];
    __shared__ __half s_p[QP_HQ][QP_BT + QP_VT_PAD];
    __shared__ int s_row[QP_BT];

    const int nv_tok = (valid != nullptr) ? valid[t] : W;
    const int j1 = (nv_tok < W) ? nv_tok : W;

    // 页表不再暂存进 smem（省 2 KB smem ⇒ 多一个常驻 CTA；每瓦片只有 16 个线程查它，
    // 且池子小、L2 命中 97%）。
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
                        const float ph = block_table[(long long) req * max_pages + pi];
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
            //
            // **8 字节一份的向量化装载**（2026-12-13 W11）：旧版每线程逐字节
            // `k[base + d]`（每个 warp 只覆盖 32 B ⇒ 1/4 条 cache line，且每 tile
            // 每线程 16 条 load + 16 条 store）。改成 `uint2`（8 B）装载 +
            // `__nv_cvt_fp8x2_to_halfraw2`（一次 2 个 fp8→half2）+ 16 B 合并写
            // `s_kd`：每线程每 tile 只剩 2 轮（load 减 8×、cvt 减 4×）。
            // 数值：逐字节与 `__nv_cvt_fp8_to_halfraw` 同值（同一条 cvt 指令的
            // 双字节版），门 = 与 warp 档对拍。
            constexpr int QP_D8 = QP_D / 8;                 // 每行的 8 字节块数（32）
            for (int i = tid; i < QP_BT * QP_D8; i += QP_THREADS) {
                const int item = i / QP_D8;
                const int d8 = (i % QP_D8) * 8;
                const int row = s_row[item];
                if (row >= 0) {
                    const long long base = (((long long) row * QP_KVH + pass) * QP_D) + d8;
                    const uint2 kv = *reinterpret_cast<const uint2 *>(k + base);
                    const uint2 vv = *reinterpret_cast<const uint2 *>(v + base);
                    const __half2_raw hk0 = __nv_cvt_fp8x2_to_halfraw2((unsigned short) kv.x, __NV_E4M3);
                    const __half2_raw hk1 = __nv_cvt_fp8x2_to_halfraw2((unsigned short) (kv.x >> 16), __NV_E4M3);
                    const __half2_raw hk2 = __nv_cvt_fp8x2_to_halfraw2((unsigned short) kv.y, __NV_E4M3);
                    const __half2_raw hk3 = __nv_cvt_fp8x2_to_halfraw2((unsigned short) (kv.y >> 16), __NV_E4M3);
                    uint4 pack;
                    pack.x = (unsigned) hk0.x | ((unsigned) hk0.y << 16);
                    pack.y = (unsigned) hk1.x | ((unsigned) hk1.y << 16);
                    pack.z = (unsigned) hk2.x | ((unsigned) hk2.y << 16);
                    pack.w = (unsigned) hk3.x | ((unsigned) hk3.y << 16);
                    *reinterpret_cast<uint4 *>(&s_kd[item][d8]) = pack;
                    // **V 自然布局 + 16 B 合并写**（2026-12-13 W13）：
                    // 旧版把 V 转置写进 `s_vt[d][item]`（每线程 16 条 2 B 散写，
                    // bank=(8·lane+9j) ⇒ 只有 4 组 bank = **8 路冲突**，ncu 实测
                    // shared store 平均 6.7 路、占 78.9% wavefront，64k 冲突/block）。
                    // 现在按自然序 `[item][d]` 一行 16 B 写（warp 内各行同 item，
                    // 8 字 4 组 bank 覆盖 32 bank，无冲突），转置交给 PV 的
                    // `ldmatrix.trans`（硬件转置，同样产 B 片）。
                    const __half2_raw hv0 = __nv_cvt_fp8x2_to_halfraw2((unsigned short) vv.x, __NV_E4M3);
                    const __half2_raw hv1 = __nv_cvt_fp8x2_to_halfraw2((unsigned short) (vv.x >> 16), __NV_E4M3);
                    const __half2_raw hv2 = __nv_cvt_fp8x2_to_halfraw2((unsigned short) vv.y, __NV_E4M3);
                    const __half2_raw hv3 = __nv_cvt_fp8x2_to_halfraw2((unsigned short) (vv.y >> 16), __NV_E4M3);
                    uint4 packv;
                    packv.x = (unsigned) hv0.x | ((unsigned) hv0.y << 16);
                    packv.y = (unsigned) hv1.x | ((unsigned) hv1.y << 16);
                    packv.z = (unsigned) hv2.x | ((unsigned) hv2.y << 16);
                    packv.w = (unsigned) hv3.x | ((unsigned) hv3.y << 16);
                    *reinterpret_cast<uint4 *>(&s_v[item][d8]) = packv;
                } else {
                    uint4 zero;
                    zero.x = zero.y = zero.z = zero.w = 0u;
                    *reinterpret_cast<uint4 *>(&s_kd[item][d8]) = zero;
                    *reinterpret_cast<uint4 *>(&s_v[item][d8]) = zero;
                }
            }
            __syncthreads();

            // ⑤ score：warp 0..3 各算 k 四等分（64 维 = 4 个 k-step）× 2 个 n8 瓦片
            if (warp < QP_SPLIT) {
                float c[2][4] = {};
                constexpr int QP_KSPLIT = QP_D / QP_SPLIT / QP_KSTEP;
                const int kbase = warp * (QP_D / QP_SPLIT);
#pragma unroll
                for (int ks = 0; ks < QP_KSPLIT; ++ks) {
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
                // **只写本 pass 有效的那 8 个头**（pass0 = 行 0..7 / pass1 = 行 8..15）：
                // 旧版两个 pass 都写满 16 行（一半是另一 kv 头的垃圾），s_sc 也要 2×。
                const int rr = (pass == 0) ? 0 : 2;
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    s_sc[warp][g][nt * 8 + 2 * t4] = c[nt][rr];
                    s_sc[warp][g][nt * 8 + 2 * t4 + 1] = c[nt][rr + 1];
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
                const int hloc = h - pass * QP_G;   // s_sc 只存本 pass 的 8 行
                const int jj = tid % QP_BT;
                float s = 0.0f;
#pragma unroll
                for (int wq = 0; wq < QP_SPLIT; ++wq) {
                    s += s_sc[wq][hloc][jj];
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
                                     ? 1.0f /* fp8: 无 vscale */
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
                // ldmatrix 的行地址：lanes 0..7 = item 0..7（k 0..7 块），
                // lanes 8..15 = item 8..15（k 8..15 块）；x2 的 16..31 忽略。
                const unsigned vrow = (unsigned) (lane & 15);
                const unsigned vbase = (unsigned) __cvta_generic_to_shared(&s_v[0][0]);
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
                    // B 片 = V[item][dcol..dcol+7] 矩阵的**转置**：ldmatrix.trans 用
                    // 硬件 transpose 直接给 B 布局（lane l 拿到 V[2·(l%4)][l/4]），
                    // 省掉 smem 转置写、且 8 行 × 16 B 在 264 halfs 行距下铺满 32 bank。
                    unsigned b0, b1;
                    const unsigned addr = vbase + (unsigned)(vrow * (QP_D + QP_D_PAD) + dcol) * 2u;
                    asm volatile(
                        "ldmatrix.sync.aligned.m8n8.x2.shared.b16.trans {%0, %1}, [%2];\n"
                        : "=r"(b0), "=r"(b1)
                        : "r"(addr));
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
            // **4 B 合并写 + 4 B gate 读**（2026-12-13 W13）：旧版每 nt 发 4 条
            // 2 B store（ncu：global store 每 sector 只用 8/32 B，est +31%）。
            // C fragment 的相邻两列本就在同一线程的 2 个 half 里 ⇒ 打包不改算术。
            const __half2 g0 =
                *reinterpret_cast<const __half2*>(gate + obase + (long long) g * D + dcol);
            const __half2 g1 =
                *reinterpret_cast<const __half2*>(gate + obase + (long long) (g + 8) * D + dcol);
            __half2 o0, o1;
            o0.x = __float2half((acc[nt][0] * inv_g) / (1.0f + expf(-__half2float(g0.x))));
            o0.y = __float2half((acc[nt][1] * inv_g) / (1.0f + expf(-__half2float(g0.y))));
            o1.x = __float2half((acc[nt][2] * inv_g8) / (1.0f + expf(-__half2float(g1.x))));
            o1.y = __float2half((acc[nt][3] * inv_g8) / (1.0f + expf(-__half2float(g1.y))));
            *reinterpret_cast<__half2*>(out + obase + (long long) g * D + dcol) = o0;
            *reinterpret_cast<__half2*>(out + obase + (long long) (g + 8) * D + dcol) = o1;
        }
    }
}
