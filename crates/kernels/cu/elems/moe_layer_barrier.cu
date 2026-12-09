// 每层 MoE 单核的**地基探针**（2026-12-13）：持久化 grid + 软件跨 CTA 栅栏
// （替代 cooperative launch —— owl 图捕获面不支持 cooperative）。
//
// 语义：每个 CTA 在每轮把自己的计数 +1，然后过栅栏（sense-reversal，免 memset），
// 共 iters 轮 ⇒ 结束时 out[i] 必须 == iters（任何 CTA 掉队/死锁都会读不到）。
//
// 栅栏安全性前提 = **全驻留**（grid ≤ SM × 每 SM 驻留块数）；host 侧用
// `cudaOccupancyMaxActiveBlocksPerMultiprocessor` 验，绝不赌。
extern "C" __global__ void owl_moe_layer_barrier_probe(
    float* __restrict__ out, volatile int* count, volatile int* sense,
    const int ncta, const int iters) {
    __shared__ int s_sense;
    if (threadIdx.x == 0) s_sense = 0;
    __syncthreads();
    for (int it = 0; it < iters; ++it) {
        if (threadIdx.x == 0) out[blockIdx.x] += 1.0f;
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0) {
            const int s = 1 - s_sense;
            s_sense = s;
            const int old = atomicAdd((int*)count, 1);
            if (old == ncta - 1) {
                *count = 0;              // 归零（下一轮用）
                __threadfence();         // 计数清零先于换代可见
                *sense = s;
            } else {
                while (*sense != s) __nanosleep(64);
            }
        }
        __syncthreads();
    }
}
