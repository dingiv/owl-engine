// ============================================================================
// FlashAttention-2 varlen 前向的 **ABI 面**(无 vendor 头)
//
// 为什么单独一个头:调度 TU(`owl_fa2.cu`)只需要三个原型;把
// `flash_fwd_launch_template.h`(cute/cutlass 全家)拉进来的代价是十几秒的
// 纯解析 + 内存,和模板实例化没关系 —— 调度 TU 不该付这份钱。
//
// 该 TU 家族的名分(2026-12-06 编译提速拆解):
//   owl_fa2.cu        —— 只管校验 + 按 head_dim 路由(便宜)
//   owl_fa2_hd64.cu   —— 只实例化 `run_mha_fwd_hdim64`(视觉塔 64)
//   owl_fa2_hd72.cu   —— 视觉塔 72 → padded 80(自研 traits;vendor 核体不动)
// 实测:合并 TU 50.6 s ⇒ 两臂并行各 ~31 s(墙钟由 51 s 降到 32 s)。
// ============================================================================
#pragma once
#include <cuda_runtime.h>
#include <cstdint>

/// q/k/v/out 均 `[total_q, heads, head_dim]` f16 连续;`cu` int32 `[batch+1]`;
/// `lse` f32 `[heads, total_q]`。返回 0 = 成功,否则 cudaError*。
extern "C" int owl_fa2_varlen_fwd_f16(
    const void* q_ptr, const void* k_ptr, const void* v_ptr,
    void* out_ptr, float* lse_ptr, int32_t* cu_dev,
    int batch, int total_q, int max_seqlen,
    int heads, int head_dim, float scale,
    cudaStream_t stream);

/// 单臂入口(只给 `owl_fa2.cu` 的调度用;参数表与上面逐字相同)
extern "C" int owl_fa2_varlen_fwd_f16_hd64(
    const void* q_ptr, const void* k_ptr, const void* v_ptr,
    void* out_ptr, float* lse_ptr, int32_t* cu_dev,
    int batch, int total_q, int max_seqlen,
    int heads, int head_dim, float scale,
    cudaStream_t stream);

extern "C" int owl_fa2_varlen_fwd_f16_hd72(
    const void* q_ptr, const void* k_ptr, const void* v_ptr,
    void* out_ptr, float* lse_ptr, int32_t* cu_dev,
    int batch, int total_q, int max_seqlen,
    int heads, int head_dim, float scale,
    cudaStream_t stream);
