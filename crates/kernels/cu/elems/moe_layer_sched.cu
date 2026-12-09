// 每层 MoE 单核的**调度层探针**（2026-12-13）：持久化工作队列 + per-expert 细粒度标志
// （替代全局栅栏：GU2 的 T=16 个 col-tile 每完成一发 atomicAdd(done[e])，down 自旋等满）。
// 载荷用哑写（out[tile]=1 / out2[e]=1），只为量**调度开销**与死锁安全。
extern "C" __global__ void owl_moe_layer_sched_probe(
    float* __restrict__ out, float* __restrict__ out2,
    int* __restrict__ next_tile, volatile int* done, volatile int* epoch,
    const int experts, const int gu_tiles, const int total, const int gen) {
    // 核内清零（世代翻转；免 host memset —— 图回放安全）
    if (blockIdx.x == 0) {
        if (threadIdx.x == 0) {
            while (*epoch != gen - 1) __nanosleep(32);
            *next_tile = 0;
            for (int e = 0; e < experts; ++e) done[e] = 0;
            __threadfence();
            *epoch = gen;
        }
    } else if (threadIdx.x == 0) {
        while (*epoch != gen) __nanosleep(32);
    }
    __syncthreads();
    // ph1：GU2 tile
    for (;;) {
        int t;
        if (threadIdx.x == 0) t = atomicAdd(next_tile, 1);
        t = __shfl_sync(0xffffffffu, t, 0);
        if (blockIdx.x == 0 && threadIdx.x == 0) { /* 保持所有 CTA 一致：广播 */ }
        // CTA 内广播（shared）
        __shared__ int s_t;
        if (threadIdx.x == 0) s_t = t;
        __syncthreads();
        t = s_t;
        if (t >= total) break;
        if (threadIdx.x == 0) {
            out[t] = 1.0f;
            const int e = t / gu_tiles;
            if (atomicAdd((int*)&done[e], 1) == gu_tiles - 1) done[e] += 0; // 满 = gu_tiles
        }
        __syncthreads();
    }
    // ph2：down（每个专家一发），自旋等该专家的 GU2 tiles 齐
    for (int e = blockIdx.x; e < experts; e += gridDim.x) {
        if (threadIdx.x == 0) {
            while (done[e] < gu_tiles) __nanosleep(64);
            out2[e] = 1.0f;
        }
    }
}
