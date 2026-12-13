// kernels/cu/elems/awq_dequant.cu —— **AWQ(int4 g32 asym) → f16 反量化**（2026-12-19）
//
// 为什么有这个核：装载期 `awq_build::dequant_u4_awq_f16_bytes` 把每个稠密件的
// int4 packed 在 **CPU** 上反解成 f16（Qwen4-AWQ 41 档实测 301 个键 / 7.3 s，
// 占整个 eval_load 的 58%）。同一份算术搬到 GPU：读 packed(0.5×字节) + scales
// + zp，直接写 f16 目标块 —— CPU 只搬原始字节。
//
// 布局（与 CPU 参考**逐位同源**，见 `awq_build.rs::dequant_u4_awq_f16_bytes`）：
//   packed : u32[out][k/8]   元素 i 的 q = (word[i/8] >> (4*(i%8))) & 0xF
//   scales : f32[out][k/32]  每 32 个 k 一个 scale（g32）
//   zp     : u32[out/8][k/32] 每 u32 装 8 行的 zp nibble（行 o 用 nibble o%8）
//   out    : f16[out][k]     w = (q - z) * s，`__float2half_rn`（= CPU ties-even）
//
// 线程映射：一个线程 = 一个 u32 词（8 个元素，必落在同一 g32 组内），
// 沿 k 连续 ⇒ 读合并、写 half2 合并。
#include <cuda_fp16.h>

extern "C" __global__ void owl_awq_dequant_u4_g32_f16(
    const unsigned int* __restrict__ packed,  // [out, k/8]
    const float* __restrict__ scales,     // [out, groups]
    const unsigned int* __restrict__ zp,      // [out/8, groups]
    const int out_rows,
    const int k,
    __half* __restrict__ out) {           // [out, k]（末参 = 输出，全仓同律）
    const int groups = k >> 5;   // k/32
    const int words = k >> 3;    // k/8
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long total = (long long)out_rows * words;
    if (idx >= total) return;
    const int o = (int)(idx / words);
    const int wi = (int)(idx - (long long)o * words);
    // 8 个元素落在同一组：组内 32 元素 = 4 个词
    const int g = wi >> 2;
    const unsigned int pk = packed[idx];
    const unsigned int zw = zp[(o >> 3) * groups + g];
    const int z = (int)((zw >> (4 * (o & 7))) & 0xF);
    const float s = scales[o * groups + g];
    __half2* o2 = reinterpret_cast<__half2*>(out + (long long)o * k + (long long)wi * 8);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int q0 = (int)((pk >> (8 * j)) & 0xF);
        const int q1 = (int)((pk >> (8 * j + 4)) & 0xF);
        o2[j] = __halves2half2(__float2half_rn((float)(q0 - z) * s),
                               __float2half_rn((float)(q1 - z) * s));
    }
}
