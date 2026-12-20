// owl native INT8 paged prefill (K int8 + V token-major int8 + P uint8), no V shadow.
// 4-warp / Bc=32 / Br=64 / D=256 (255 regs + 43KB smem ⇒ 2 CTA/SM = 8 warps).
// KV split + reduce for large prefill chunks. 2026-12-19:消除 shared
// bank conflict(ld 281.8M→0, st 98.2M→≈0) + 2 CTA 相位独立;输出逐字节一致。
//
// 2026-11-03 质量复测:此前 P8/P24 的 32k 失败根因是 norm_rope 归约/K scale/
// V scale 的旧 bug,不是 P 精度。修复后 P8 在 27B 32k/64k/100k needle 全过,
// 因此生产 PV 回到单平面 P8(1 个 mma / 32 keys),不再付 P24/P32 的 3~4 倍税。
#include "int8_attn_helpers.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cstdint>

using namespace owl_int8_attn;

namespace {
constexpr int D = 256;
constexpr int Br = 64;
constexpr int Bc = 32;
constexpr int DB16 = D / 2;
constexpr int Threads = 128;
// 标准 attention logits = q·k / sqrt(D);D=256 ⇒ 1/16。
constexpr float AttnScale = 1.0f / 16.0f;
constexpr int QBytes = Br * D;
constexpr int KBytes = 8 * 1024;
constexpr int VBytes = 8 * 1024;
constexpr int KVBytes = KBytes + VBytes;  // 单 K 缓冲 + V
constexpr int PBytes = Br * (Bc / 2) * 2;
constexpr int ScaleBytes = 8 * Bc * sizeof(float);
constexpr int VSBytes = Bc * sizeof(float);
// token-major V 的 8KB staging:cp.async 先按 [token][dim] 连续读,
// 再在 shared 内转成 PV 所需的 dim-major b16。池布局只此一处换序。
constexpr int VTBytes = Bc * D;
constexpr int SmemBytes = QBytes + KVBytes + PBytes + ScaleBytes + VSBytes + VTBytes;

__device__ __forceinline__ int swz(int row, int col) { return (((col >> 3) ^ (row & 7)) << 3) | (col & 7); }
// P/V 的行宽只有 32B(16×u16)=8 banks;8 行 ldmatrix 覆盖 256B=2 个
// bank 周期,row 与 row+4 基址相同。必须用 row bit2 异或 16B chunk,
// 否则每个 LDSM.16.M88.2/x4 phase 都是 2-way 冲突(row0/4 撞)。
__device__ __forceinline__ int swz_p(int row, int col) { return (((col >> 3) ^ ((row >> 2) & 1)) << 3) | (col & 7); }
__device__ __forceinline__ int swz_v(int row, int col) { return (((col >> 3) ^ ((row >> 2) & 1)) << 3) | (col & 7); }
// V 转置写:一个 warp 固定 dd,写 d = dq*4+dd 的 8 行。行步长 32B=8 banks
// ⇒ 原行号 d 的低 2 位不随 dq 变,8 行全落在同一组 8 bank(8 wavefront vs
// 理想 2,实测 73.76M 冲突)。把行号低 2 位与 (d>>2)&3 异或后,4 个 dq 组
// 分散到 4 组 bank × 4 个 kq 槽 = 32 bank 全覆盖,回到理想 2 wavefront。
__device__ __forceinline__ int v_row(int d) { return d ^ ((d >> 2) & 3); }
__device__ __forceinline__ uint32_t p_code8(float p, float inv) {
    uint32_t r;
    asm("cvt.rni.sat.u8.f32 %0, %1;" : "=r"(r) : "f"(p * inv));
    return r;
}
__device__ __forceinline__ float ex2f_fast(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
// ---------------------------------------------------------------------------
// staging(K/scales 装载)的**块不变量**
//
// K/scale 两处装载都是"线程 t 固定负责若干 chunk、跨块只换页基址",
// 同一线程的各 chunk 只差**常数步长**(key_l += 8 / d += 64 / g += 4),
// 并且 swizzle 里用到的低位(key_l&7 / d&1)在块间、chunk 间都不变。原实现把
// `chunk/16`、`i/Bc` 这类**有符号除法**(SASS 上是 SHF+LEA.HI+LOP3 四条一套)
// 与 swizzle 每 chunk 重算一遍,还把 `block_table[nk]` 每 chunk 重载一次
// (LDG + F2I)—— 每块 ~230 条整数指令(占循环体 12%)。
// 这里把地址数学整体提出块循环:块内只剩 1 次页号读取 + 常数步长加法。
// ---------------------------------------------------------------------------
struct StageGeom {
    // 每线程迭代数
    int k_iters;
    int s_iters;
    // 迭代步长(= 跨线程覆盖同一 tile 的"跳跃")
    int k_step;
    int s_step;
    // 本线程首个元素
    int k_smem0;
    int k_off0;
    int k_key0;
    int s_smem0;
    int s_off0;
    int s_key;
};

__device__ __forceinline__ StageGeom stage_geom(int tid, int Hkv, int page) {
    StageGeom g;
    // 线程 t 负责 chunk = t + Threads*j；chunk → (key_l, d) 是 chunk/16, chunk%16
    // ⇒ key_l = t/16 + (Threads/16)j,d 不变;scale 侧 g = t/32 +
    // (Threads/32)j,key 不变。**步长按 Threads 算,不是按迭代数。**
    constexpr int KIters = (Bc * (D / 16)) / Threads;
    constexpr int SIters = (8 * Bc) / Threads;
    constexpr int KStep = Threads / (D / 16);
    constexpr int SStep = Threads / Bc;
    g.k_iters = KIters;
    g.s_iters = SIters;
    g.k_step = KStep;
    g.s_step = SStep;
    const int k_key_l0 = tid / (D / 16);
    const int k_d = (tid % (D / 16)) * 16;
    g.k_key0 = k_key_l0;
    g.k_smem0 = k_key_l0 * D + swz(k_key_l0, k_d / 2) * 2;
    g.k_off0 = k_key_l0 * Hkv * D + k_d;
    g.s_key = tid % Bc;
    g.s_smem0 = tid;
    g.s_off0 = (tid % Bc) * Hkv * 8 + (tid / Bc);
    return g;
}

}  // namespace

extern "C" __global__ void owl_int8_prefill_paged_split(const int8_t* __restrict__ q,
                              const float* __restrict__ qscale,
                              const int8_t* __restrict__ k,
                              const __half* __restrict__ kscale,
                              const int8_t* __restrict__ v,
                              const __half* __restrict__ vscale,
                              const float* __restrict__ block_table,
                              float* __restrict__ partial, int T, int L, int Hq, int Hkv,
                              int page, int base_pos, int nparts,
                              const __half* __restrict__ dep_k,
                              const __half* __restrict__ dep_v) {
    (void)dep_k;
    (void)dep_v;
    extern __shared__ __align__(16) int8_t smem[];
    int8_t* qs = smem;
    int8_t* ks0 = smem + QBytes;
    uint16_t* v_b16 = reinterpret_cast<uint16_t*>(smem + QBytes + KBytes);
    uint16_t* p_b16 = reinterpret_cast<uint16_t*>(smem + QBytes + KVBytes);
    float* kscale0 = reinterpret_cast<float*>(smem + QBytes + KVBytes + PBytes);
    float* vscale_s = reinterpret_cast<float*>(reinterpret_cast<int8_t*>(kscale0) + ScaleBytes);
    int8_t* s_vt = reinterpret_cast<int8_t*>(smem + QBytes + KVBytes + PBytes +
                                            ScaleBytes + VSBytes);
    __half* q_b16 = reinterpret_cast<__half*>(qs);

    const int q_block = blockIdx.x;
    const int q_head = blockIdx.y;
    const int part = blockIdx.z;
    const int q0 = q_block * Br;
    const int kv_head = q_head / (Hq / Hkv);
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (q0 >= T) return;
    // 本核 K 预取按 `block_table[nk]`(每块一页)寻址 ⇒ **要求 page == Bc**。
    // 形状族已强约束(page=32),这里显式拒一次,不留"两种寻址并存"的暗门。
    if (page != Bc) return;

    for (int chunk = tid; chunk < Br * (D / 16); chunk += Threads) {
        const int row = chunk / (D / 16);
        const int d = (chunk % (D / 16)) * 16;
        if (q0 + row >= T) continue;
        cp_async<16, Cache::cg>(&qs[row * D + swz(row, d / 2) * 2],
                                &q[((size_t)(q0 + row) * Hq + q_head) * D + d]);
    }
    const int max_query_abs = base_pos + q0 + Br - 1;
    const int key_blocks = (max_query_abs < L ? max_query_abs : L - 1) / Bc + 1;
    // KV 分片：按 key block 切，每片独立 online softmax；reduce 核归并。
    const int kb_per = (key_blocks + nparts - 1) / nparts;
    const int kb_begin = part * kb_per;
    const int kb_end = min(key_blocks, kb_begin + kb_per);
    const int kb_first = min(kb_begin, key_blocks - 1);

    const StageGeom sg = stage_geom(tid, Hkv, page);
    // Prologue K0 + scales(块不变量 + 常数步长,见 StageGeom)。
    {
        const int phys0 = static_cast<int>(block_table[kb_first]);
        const int8_t* kpage = k + (size_t)phys0 * page * Hkv * D + (size_t)kv_head * D;
#pragma unroll
        for (int j = 0; j < sg.k_iters; ++j) {
            int8_t* dst = ks0 + sg.k_smem0 + j * (sg.k_step * D);
            const int key = sg.k_key0 + j * sg.k_step;
            if (key < L) {
                cp_async<16, Cache::cg>(dst, kpage + sg.k_off0 + j * (sg.k_step * Hkv * D));
            } else {
                store_vec(dst, make_int4(0, 0, 0, 0));
            }
        }
        const __half* sbase =
            kscale + (size_t)phys0 * page * Hkv * 8 + (size_t)kv_head * 8;
#pragma unroll
        for (int j = 0; j < sg.s_iters; ++j) {
            const float raw = __half2float(sbase[sg.s_off0 + j * sg.s_step]);
            kscale0[sg.s_smem0 + j * (sg.s_step * Bc)] = (sg.s_key < L) ? raw : 0.0f;
        }
        if (tid < Bc) {
            const float raw = __half2float(vscale[(size_t)(phys0 * page + tid) * Hkv + kv_head]);
            vscale_s[tid] = (tid < L) ? raw : 1.0f;
        }
    }
    cp_commit(); cp_wait<0>(); __syncthreads();

    const int gid = lane >> 2;
    const int lid = lane & 3;
    const int a_mat = lane >> 3;
    const int a_rin = lane & 7;
    const int a_rowoff = a_rin + ((a_mat & 1) << 3);
    const int a_coloff = (a_mat >> 1) << 3;
    const int b_rin = lane & 7;
    const int b_koff = ((lane >> 3) & 1) << 3;
    const int row_base = warp * 16;
    // PV V 的 ldmatrix 地址按 n 奇偶拆成两条等差基址(n+=2 步进 16 行 =
    // 512B),避免 32 次展开里重复算 v_row/swz_v(静态多 ~250 条整数指令)。
    const int v_rlo = b_rin & 3;
    const int v_h = b_rin >> 2;
    const int v_col = (((lane >> 3) & 1) ^ v_h) << 3;
    const int v_low_even = (v_h << 2) + (v_rlo ^ v_h);
    const int v_low_odd = (v_h << 2) + (v_rlo ^ (v_h ^ 2));
    const uint32_t v_base_even =
        smem_addr(&v_b16[v_low_even * (Bc / 2) + v_col]);
    const uint32_t v_base_odd =
        smem_addr(&v_b16[(8 + v_low_odd) * (Bc / 2) + v_col]);
    const float scale_l2 = 1.4426950408889634f;


    const int row0 = row_base + gid;
    const int row1 = row0 + 8;
    const int tile_rows = min(Br, T - q0);
    float qsg0[8], qsg1[8];
#pragma unroll
    for (int g = 0; g < 8; ++g) {
        qsg0[g] = (row0 < tile_rows)
                      ? qscale[((size_t)(q0 + row0) * Hq + q_head) * 8 + g] * AttnScale
                      : 0.0f;
        qsg1[g] = (row1 < tile_rows)
                      ? qscale[((size_t)(q0 + row1) * Hq + q_head) * 8 + g] * AttnScale
                      : 0.0f;
    }
    const int qabs0 = (row0 < tile_rows) ? base_pos + q0 + row0 : -1;
    const int qabs1 = (row1 < tile_rows) ? base_pos + q0 + row1 : -1;
    // 用 **有限** 的极小值而不是 -inf 起跑:全掩码块(越界行/未来块)里
    // nm = max(run_m, bm) 因此有限 ⇒ exp2(-inf - finite) = 0,不需要每条 p
    // 都套一层「score > -inf ? ... : 0」的 FSETP+FSEL(每块 32 条)。
    constexpr float kNegHuge = -1e30f;
    float run_m0 = kNegHuge, run_m1 = kNegHuge;
    float run_l0 = 0.0f, run_l1 = 0.0f;

    float acc[32][4];
#pragma unroll
    for (int n = 0; n < 32; ++n)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[n][j] = 0.0f;

    for (int kb = kb_begin; kb < kb_end; ++kb) {
        const int tile_k0 = kb * Bc;
        __half* k_b16 = reinterpret_cast<__half*>(smem + QBytes);
        float* kscale_s = kscale0;
        // V 预取,与 QK 重叠;K 单缓冲在 QK 完成后由下一轮 prefetch 覆盖。
        // token-major 源:[key, Hkv, D],每个 key 的 D 字节连续 ⇒ 与 K 同款
        // **块不变量 + 常数步长**(线程 t 的相邻 chunk 只差 key += Threads/16):
        // 每块省掉 4 次 `chunk/16` 与 4 套 64 位地址重算。
        //
        // s_vt 按 16B chunk swizzle(低 3 位按 key>>3 的 bit1-2 异或):
        //   chunk' = chunk ^ (((key >> 3) & 3) << 1)
        // 转置阶段每线程的 8 个 key 同属一组(kq = key>>3),若不 swizzle,
        // 不同 kq 但相同 dq 的 4 个线程命中同一 bank(4-way);swizzle 后同一
        // warp 的 32 个 LDS.32 覆盖 0..31 全部 bank(零冲突)。
        {
            const int v_page = static_cast<int>(block_table[kb]);  // page==Bc ⇒ 块号即页号
            constexpr int VIters = (Bc * (D / 16)) / Threads;
            constexpr int VStep = Threads / (D / 16);   // key 步长
            const int key0 = tid / (D / 16);
            const int off = (tid % (D / 16)) * 16;
            const int8_t* vsrc =
                v + ((size_t)v_page * page + key0) * Hkv * D + (size_t)kv_head * D + off;
#pragma unroll
            for (int j = 0; j < VIters; ++j) {
                const int key = key0 + j * VStep;
                const int chunk = (off >> 4) ^ (((key >> 3) & 3) << 1);
                cp_async<16, Cache::cg>(s_vt + key * D + chunk * 16,
                                        vsrc + j * (VStep * Hkv * D));
            }
        }
        cp_commit();  // V group;K[buf] already resident

        float score[4][4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
#pragma unroll
            for (int j = 0; j < 4; ++j) score[nt][j] = 0.0f;

#pragma unroll
        for (int grp = 0; grp < 4; ++grp) {
            unsigned af[2][4];
#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                const int kk_abs = grp * 2 + kk;
                const int acol = kk_abs * 16 + a_coloff;
                ldmatrix_x4(af[kk][0], af[kk][1], af[kk][2], af[kk][3],
                            smem_addr(&q_b16[(row_base + a_rowoff) * DB16 +
                                             swz(row_base + a_rowoff, acol)]));
            }
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int kk0 = nt * 8 + 2 * lid;
#pragma unroll
                for (int kk = 0; kk < 2; ++kk) {
                    const int kk_abs = grp * 2 + kk;
                    const int brow = nt * 8 + b_rin;
                    const int bcol = kk_abs * 16 + b_koff;
                    unsigned bf[2];
                    ldmatrix_x2(bf[0], bf[1],
                                smem_addr(&k_b16[brow * DB16 + swz(brow, bcol)]));
                    int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
                    mma_s8(c0, c1, c2, c3, af[kk][0], af[kk][1], af[kk][2], af[kk][3],
                           bf[0], bf[1]);
                    const int g = grp * 2 + kk;
                    const float gs0 = kscale_s[g * Bc + kk0];
                    const float gs1 = kscale_s[g * Bc + kk0 + 1];
                    score[nt][0] += static_cast<float>(c0) * (qsg0[g] * gs0);
                    score[nt][1] += static_cast<float>(c1) * (qsg0[g] * gs1);
                    score[nt][2] += static_cast<float>(c2) * (qsg1[g] * gs0);
                    score[nt][3] += static_cast<float>(c3) * (qsg1[g] * gs1);
                }
            }
        }

        float bm0 = -CUDART_INF_F, bm1 = -CUDART_INF_F;
        // 因果掩码只在**对角块**做:块尾 key ≤ 本 tile 最小 query 绝对位置时,
        // 掩码对所有行恒不触发(严格因果)。`key_blocks` 是按**最大** query 圈定的,
        // 所以早行所在的块仍需要对角逐块掩码 —— 判据必须用 min(base_pos+q0)。
        // 越界行(row>=tile_rows)结果不写出 ⇒ 它们不需要掩码。
        // 指令账(issue-bound 核):非对角块每块省 ~40 条 ISETP/FSEL。
        const bool tail_mask = (tile_k0 + Bc - 1) > (base_pos + q0);
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            if (tail_mask) {
                const int key0 = tile_k0 + nt * 8 + 2 * lid;
                const int key1 = key0 + 1;
                if (key0 > qabs0) score[nt][0] = -CUDART_INF_F;
                if (key1 > qabs0) score[nt][1] = -CUDART_INF_F;
                if (key0 > qabs1) score[nt][2] = -CUDART_INF_F;
                if (key1 > qabs1) score[nt][3] = -CUDART_INF_F;
            }
            bm0 = fmaxf(bm0, fmaxf(score[nt][0], score[nt][1]));
            bm1 = fmaxf(bm1, fmaxf(score[nt][2], score[nt][3]));
        }
        bm0 = warp_max<4>(bm0, 0xffffffffu);
        bm1 = warp_max<4>(bm1, 0xffffffffu);

        const float nm0 = fmaxf(run_m0, bm0);
        const float nm1 = fmaxf(run_m1, bm1);
        // run_m 起跑 -1e30 ⇒ 首块(ex2(-huge))与全掩码块都自然得 0,无需分支。
        // ⚠️ 2026-12-19 正确性修：不能写成 fma(run_m, scale, -(nm*scale))。
        // 分片核的某个 part 首块可能对整个 q tile 全掩码（尤其 nparts 切点落在
        // 因果前沿之后）；此时 run_m = nm = -1e30，但 `nm*scale` 先按 f32 舍入，
        // fma 与它相减会放大为 ~1e23 的指数 ⇒ ex2(±huge)=0/∞，导致
        // run_l=0*∞=NaN，归并核 `lsum > 0` 为假 ⇒ 整行输出全 0。先算
        // `(run_m - nm)` 在同值时精确为 0（alpha=1），全掩码块不再毒化。
        const float alpha0 = ex2f_fast((run_m0 - nm0) * scale_l2);
        const float alpha1 = ex2f_fast((run_m1 - nm1) * scale_l2);
        float pmaxv0 = 0.0f, pmaxv1 = 0.0f;
        float inv0 = 0.0f, inv1 = 0.0f;
        float ps0 = (1.0f / 255.0f), ps1 = (1.0f / 255.0f);
        const float nm0s = nm0 * scale_l2;
        const float nm1s = nm1 * scale_l2;
        float sum0 = 0.0f, sum1 = 0.0f;
        float pv[4][4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            // 掩码行 score = -inf ⇒ ex2(-inf) = +0(PTX 定义),不需要 select。
            const float p00 = ex2f_fast(__fmaf_rn(score[nt][0], scale_l2, -nm0s));
            const float p01 = ex2f_fast(__fmaf_rn(score[nt][1], scale_l2, -nm0s));
            const float p10 = ex2f_fast(__fmaf_rn(score[nt][2], scale_l2, -nm1s));
            const float p11 = ex2f_fast(__fmaf_rn(score[nt][3], scale_l2, -nm1s));
            sum0 += p00 + p01;
            sum1 += p10 + p11;
            const int col0 = nt * 8 + 2 * lid;
            pv[nt][0] = p00 * vscale_s[col0];
            pv[nt][1] = p01 * vscale_s[col0 + 1];
            pv[nt][2] = p10 * vscale_s[col0];
            pv[nt][3] = p11 * vscale_s[col0 + 1];
            pmaxv0 = fmaxf(pmaxv0, fmaxf(pv[nt][0], pv[nt][1]));
            pmaxv1 = fmaxf(pmaxv1, fmaxf(pv[nt][2], pv[nt][3]));
        }
        pmaxv0 = warp_max<4>(pmaxv0, 0xffffffffu);
        pmaxv1 = warp_max<4>(pmaxv1, 0xffffffffu);
        ps0 = pmaxv0 > 0.0f ? pmaxv0 * (1.0f / 255.0f) : (1.0f / 255.0f);
        ps1 = pmaxv1 > 0.0f ? pmaxv1 * (1.0f / 255.0f) : (1.0f / 255.0f);
        inv0 = pmaxv0 > 0.0f ? 255.0f / pmaxv0 : 0.0f;
        inv1 = pmaxv1 > 0.0f ? 255.0f / pmaxv1 : 0.0f;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int col0 = nt * 8 + 2 * lid;
            const uint32_t c00 = p_code8(pv[nt][0], inv0);
            const uint32_t c01 = p_code8(pv[nt][1], inv0);
            const uint32_t c10 = p_code8(pv[nt][2], inv1);
            const uint32_t c11 = p_code8(pv[nt][3], inv1);
            const int p0 = row0 * (Bc / 2) + swz_p(row0, col0 / 2);
            const int p1 = row1 * (Bc / 2) + swz_p(row1, col0 / 2);
            p_b16[p0] = static_cast<uint16_t>((c00 & 0xff) | ((c01 & 0xff) << 8));
            p_b16[p1] = static_cast<uint16_t>((c10 & 0xff) | ((c11 & 0xff) << 8));
        }
        sum0 = warp_sum<4>(sum0, 0xffffffffu);
        sum1 = warp_sum<4>(sum1, 0xffffffffu);
        run_l0 = __fmaf_rn(run_l0, alpha0, sum0);
        run_l1 = __fmaf_rn(run_l1, alpha1, sum1);
        run_m0 = nm0;
        run_m1 = nm1;
#pragma unroll
        for (int n = 0; n < 32; ++n) {
            acc[n][0] *= alpha0;
            acc[n][1] *= alpha0;
            acc[n][2] *= alpha1;
            acc[n][3] *= alpha1;
        }

        cp_wait<0>(); // V 预取完成
        __syncthreads();
        // K(kb+1) 预取,与 PV(kb) 重叠;写另一 K 缓冲。
        if (kb + 1 < kb_end) {
            const int nk = kb + 1;
            const int phys = static_cast<int>(block_table[nk]);   // 每块只读一次
            int8_t* nks = smem + QBytes;
            const int8_t* kpage = k + (size_t)phys * page * Hkv * D + (size_t)kv_head * D;
            // 整块都在界内(常态,>99%)走无分支快路径;只有尾块逐 chunk 判。
            if (nk * Bc + Bc <= L) {
#pragma unroll
                for (int j = 0; j < sg.k_iters; ++j) {
                    cp_async<16, Cache::cg>(nks + sg.k_smem0 + j * (sg.k_step * D),
                                            kpage + sg.k_off0 + j * (sg.k_step * Hkv * D));
                }
            } else {
#pragma unroll
                for (int j = 0; j < sg.k_iters; ++j) {
                    int8_t* dst = nks + sg.k_smem0 + j * (sg.k_step * D);
                    const int key = sg.k_key0 + j * sg.k_step;
                    if (nk * Bc + key < L) {
                        cp_async<16, Cache::cg>(dst,
                                                kpage + sg.k_off0 + j * (sg.k_step * Hkv * D));
                    } else {
                        store_vec(dst, make_int4(0, 0, 0, 0));
                    }
                }
            }
            const __half* sbase =
                kscale + (size_t)phys * page * Hkv * 8 + (size_t)kv_head * 8;
#pragma unroll
            for (int j = 0; j < sg.s_iters; ++j) {
                const float raw = __half2float(sbase[sg.s_off0 + j * sg.s_step]);
                kscale0[sg.s_smem0 + j * (sg.s_step * Bc)] =
                    (nk * Bc + sg.s_key < L) ? raw : 0.0f;
            }
            if (tid < Bc) {
                const float raw = __half2float(vscale[(size_t)(phys * page + tid) * Hkv + kv_head]);
                vscale_s[tid] = (nk * Bc + tid < L) ? raw : 1.0f;
            }
            cp_commit();
        }

        // s_vt[key][d](token-major int8 staging)→ v_b16[d][pair](2 keys/16bit),
        // 供 P8 的 u8s8 PV 使用(不改 P 量化/softmax 数值路径)。
        //
        // **4 维 × 8 key 一块**:每 key 一次 LDS.32(4 个连续 dim)+ 6 条 PRMT
        // 拼 2 个 32 位字 + 1 条 STS.64。原实现按 dim 做 32 条**字节** LDS
        // (64 条/线程)+ 16 个 uint16 临时量(压出 STACK 96 溢出);本版
        // 16 条 LDS + 48 条 PRMT,零临时数组。
        {
            constexpr int Units = (Bc / 8) * (D / 4);   // 4 组 key-pair × 64 组 dim
            constexpr int Per = Units / Threads;        // 1
            static_assert(Units % Threads == 0);
#pragma unroll
            for (int u0 = 0; u0 < Per; ++u0) {
                const int u = tid + u0 * Threads;
                const int kq = u & 3;                   // 4 个 key-pair 一组(key 8 个)
                const int dq = u >> 2;                  // 4 个 dim 一组
                const int k0 = kq * 8;
                const int d0 = dq * 4;
                // 与 V 预取同一 swizzle:key = kq*8+j ⇒ (key>>3)&3 == kq。
                const int vt_chunk = (d0 >> 4) ^ (kq << 1);
                const int vt_off = (vt_chunk << 4) | ((dq & 3) << 2);
                // v_b16 写地址 = (dq*4 + (dd^(dq&3)))*16 + swz_v(d,kq*4)。
                // 预计算常量部分,dd 只改低 4 位行偏移。
                const int v_swz_col =
                    (((kq >> 1) ^ (dq & 1)) << 3) | ((kq & 1) << 2);
                const int v_store_base = (dq << 6) + v_swz_col;
                const int v_store_mask = dq & 3;
                uint32_t b[8];
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    b[j] = *reinterpret_cast<const uint32_t*>(&s_vt[(k0 + j) * D + vt_off]);
#pragma unroll
                for (int dd = 0; dd < 4; ++dd) {
                    // sel:byte0 = x[dd], byte1 = y[dd](高两字节不用)
                    const uint32_t sel = static_cast<uint32_t>(dd) |
                                         (static_cast<uint32_t>(dd + 4) << 4);
                    const uint32_t w0 = __byte_perm(b[0], b[1], sel);
                    const uint32_t w1 = __byte_perm(b[2], b[3], sel);
                    const uint32_t w2 = __byte_perm(b[4], b[5], sel);
                    const uint32_t w3 = __byte_perm(b[6], b[7], sel);
                    // lo = 4 字节 = pair(k0,k0+1) + pair(k0+2,k0+3)
                    const uint32_t lo = __byte_perm(w0, w1, 0x5410);
                    const uint32_t hi = __byte_perm(w2, w3, 0x5410);
                    uint32_t* dst = reinterpret_cast<uint32_t*>(
                        &v_b16[v_store_base + ((dd ^ v_store_mask) << 4)]);
                    dst[0] = lo;
                    dst[1] = hi;
                }
            }
        }
        __syncthreads();

        uint32_t a[4];
        ldmatrix_x4(a[0], a[1], a[2], a[3],
                    smem_addr(&p_b16[(row_base + a_rowoff) * (Bc / 2) +
                                     swz_p(row_base + a_rowoff, a_coloff)]));
#pragma unroll
        for (int n = 0; n < 32; ++n) {
            uint32_t b[2];
            const uint32_t v_addr = ((n & 1) ? v_base_odd : v_base_even) +
                                    static_cast<uint32_t>((n >> 1) * 512);
            ldmatrix_x2(b[0], b[1], v_addr);
            int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
            mma_u8s8(c0, c1, c2, c3, a[0], a[1], a[2], a[3], b[0], b[1]);
            acc[n][0] = __fmaf_rn(static_cast<float>(c0), ps0, acc[n][0]);
            acc[n][1] = __fmaf_rn(static_cast<float>(c1), ps0, acc[n][1]);
            acc[n][2] = __fmaf_rn(static_cast<float>(c2), ps1, acc[n][2]);
            acc[n][3] = __fmaf_rn(static_cast<float>(c3), ps1, acc[n][3]);
        }
        if (kb + 1 < kb_end) cp_wait<0>();
        __syncthreads();
    }

    // 写 partial/统计（f32）：[(part*T + row)*Hq + head]*(D+2) + d。
    // 空分片（kb_begin >= key_blocks）自然保持 m=-1e30/l=0/acc=0。
    const size_t row_stride = (size_t)Hq * (D + 2);
    const size_t part_base = (size_t)part * (size_t)T * row_stride;
#pragma unroll
    for (int n = 0; n < 32; ++n) {
        const int d0 = n * 8 + 2 * lid;
        if (row0 < tile_rows) {
            float* p = partial + part_base + (size_t)(q0 + row0) * row_stride +
                       (size_t)q_head * (D + 2);
            p[d0] = acc[n][0];
            p[d0 + 1] = acc[n][1];
        }
        if (row1 < tile_rows) {
            float* p = partial + part_base + (size_t)(q0 + row1) * row_stride +
                       (size_t)q_head * (D + 2);
            p[d0] = acc[n][2];
            p[d0 + 1] = acc[n][3];
        }
    }
    if (lid == 0) {
        if (row0 < tile_rows) {
            float* p = partial + part_base + (size_t)(q0 + row0) * row_stride +
                       (size_t)q_head * (D + 2);
            p[D] = run_m0;
            p[D + 1] = run_l0;
        }
        if (row1 < tile_rows) {
            float* p = partial + part_base + (size_t)(q0 + row1) * row_stride +
                       (size_t)q_head * (D + 2);
            p[D] = run_m1;
            p[D + 1] = run_l1;
        }
    }
}

// 归并：partial [nparts,T,Hq,D+2] -> out [T,Hq,D]（f16）。
// 每 block 一个 (row,head)，256 线程覆盖 D=256；统计量每线程重复算（8 片，极便宜）。
extern "C" __global__ void owl_int8_prefill_reduce(const float* __restrict__ partial,
                                                   __half* __restrict__ out,
                                                   int T, int Hq, int nparts) {
    const int idx = blockIdx.x;
    if (idx >= T * Hq) return;
    const int row = idx / Hq;
    const int head = idx % Hq;
    const int d = threadIdx.x;
    const size_t row_stride = (size_t)Hq * (D + 2);
    float m = -1e30f;
    for (int p = 0; p < nparts; ++p) {
        const float* base = partial + ((size_t)p * T + row) * row_stride +
                            (size_t)head * (D + 2);
        m = fmaxf(m, base[D]);
    }
    float lsum = 0.0f;
    float acc = 0.0f;
    for (int p = 0; p < nparts; ++p) {
        const float* base = partial + ((size_t)p * T + row) * row_stride +
                            (size_t)head * (D + 2);
        const float pm = base[D];
        const float w = exp2f((pm - m) * 1.4426950408889634f);
        lsum += base[D + 1] * w;
        acc += base[d] * w;
    }
    out[((size_t)row * Hq + head) * D + d] =
        __float2half_rn(lsum > 0.0f ? acc / lsum : 0.0f);
}
