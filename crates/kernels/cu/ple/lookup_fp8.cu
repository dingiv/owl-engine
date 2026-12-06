// owl_ple_lookup_fp8 —— PLE host 表 UVA 查表 + FP8(E4M3FN)→ f16 反量化。
//
// 语义(与 `crates/models/src/ple/table.rs::PleTable::lookup_into` 逐元素
// 等价,只是落点从 f32 换成 f16):
//
//   out[i*dim + j] = f16( e4m3_to_f32( table[ ids[i]*dim + j ] ) * scale )
//
// 三个事实决定了这条核的形态:
// 1. **table 在 pinned host-mapped 段**(`cuMemHostAlloc(MAPPED|PORTABLE)`),
//    `table` 形参拿到的就是**设备别名指针**(UVA 直读)。段由
//    `engine::mem::ple_host::PleHostTable` 分配,查表**零 H2D 拷贝**;
// 2. **ids 是设备侧 u32**(每 token × heads 一行);行号 < 2^32(320M 行表);
// 3. **一个核完成查询+反量化**(不做两段式 staging):输出 f16 直接可喂
//    gate/conv;f32 中间量只活在寄存器里。
//
// 反量化口径 = NVIDIA E4M3FN(`__NV_E4M3`:无 inf、exp=15/mant=7 是 NaN、
// 最大有限值 448);host 参考实现在 `models::ple::fp8`(同一套语义,
// 由 P2 的 GPU/CPU 逐行对拍门锁住)。
//
// 图捕获:全部输入(ids / 输出 / 标量)都是固定形状 + 无宿主工作 ⇒ 可入图;
// host 段在整图生命周期内常驻(表只读,装载期一次灌入)。

#include <cuda_fp8.h>
#include <cuda_fp16.h>
#include <cstddef>

extern "C" __global__ void owl_ple_lookup_fp8(
    const unsigned int* __restrict__ ids,    // [n_ids] 设备侧行号
    const unsigned char* __restrict__ table, // [rows, dim] pinned host-mapped(FP8)
    size_t n_ids,
    size_t dim,                              // 每行字节数(= ple_embed_dim / heads)
    float scale,                             // per-tensor 反量化缩放(host 标量)
    __half* __restrict__ out)                // [n_ids, dim]
{
    const size_t total = n_ids * dim;
    const size_t stride = (size_t)blockDim.x * (size_t)gridDim.x;
    for (size_t i = (size_t)blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < total;
         i += stride) {
        const size_t row = i / dim;
        const size_t col = i - row * dim;
        const size_t src = (size_t)ids[row] * dim + col;
        // E4M3FN → f16 是无损的(表值都落在 f16 可表示集合内);
        // 再经 f32 × scale 后按 RNE 落回 f16 —— 与 host 参考同序。
        const __half_raw hr = __nv_cvt_fp8_to_halfraw(table[src], __NV_E4M3);
        const float v = __half2float(__half(hr)) * scale;
        out[i] = __float2half_rn(v);
    }
}
