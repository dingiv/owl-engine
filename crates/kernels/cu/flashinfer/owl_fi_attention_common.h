// ============================================================================
// owl FlashInfer prefill adapter —— **共享头**(2026-10-15 拆 TU 用)
//
// 为什么拆:换源到上游 0.6.18 后,`owl_fi_attention.cu` 单个 TU 里同时实例化
// **f16 臂**与 **fp8 臂**两套 `BatchPrefillWithPagedKVCacheDispatched<...>`
// (每套还要 × SAME_KV_STRIDES{true,false} × CTA_TILE_Q{64,128,256} ×
// HEAD_DIM{64,128,256}),ptxas 单个 TU 上病态(实测卡住分钟级)。
// 拆法 = **按 KV dtype 臂拆 TU**:模板体放本头(两 TU 各自实例化自己那份),
// f16 臂住 `owl_fi_attention.cu`(plan 也住那里),fp8 臂住
// `owl_fi_attention_fp8.cu`。**ABI 逐字未变**(三个 extern "C" 符号名/签名不动)
// ⇒ Rust 侧零改动;`build.rs` 编两个 TU 进同一个 `.a`。
//
// 本头只放**模板与常量**,不放 `extern "C"` 定义(符号唯一性)。
// ============================================================================
#pragma once
// 算子侧唯一日志出口(编译门 OWL_LOG_ENABLED + 运行期 level/tag)
#include "owl_log.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include <flashinfer/attention/prefill.cuh>
#include <flashinfer/attention/scheduler.cuh>
#include <flashinfer/attention/default_prefill_params.cuh>
#include <flashinfer/attention/variants.cuh>
#include <flashinfer/page.cuh>
#include <flashinfer/pos_enc.cuh>
#include <flashinfer/utils.cuh>

using namespace flashinfer;

using OwlQ = half;
using OwlOut = half;
using OwlId = int32_t;
/// 变体:无 custom mask / **滑窗开** / 无 softcap / 无 alibi。
///
/// 滑窗模板位为什么恒开(2026-12-03 M0 定谳):`DefaultAttention` 的构造器把
/// `params.window_left < 0` 归一成 `window_left = kv_len` ⇒ 掩码条件
/// `kv_idx + qo_len + window_left >= kv_len + qo_idx` 退化为
/// `kv_idx >= qo_idx - qo_len`(恒真) ⇒ **关窗档逐值不变**;而滑窗档必须
/// 编进这个分支 —— 只设 `params.window_left` 是不够的:核内的
/// `kv_start_idx` 会用新值右移 chunk 起点(T=1 恰好正确),但**逐行掩码**
/// (`use_sliding_window=false` 时整段不编)缺席 ⇒ 同一 q tile 的后排行会
/// 看到窗口外 token(T=512 实测 max|Δ|=6.1e-3,rel_rms=0.12)。
using OwlFiAttention = DefaultAttention<false, true, false, false>;

constexpr PosEncodingMode OWL_POS_MODE = PosEncodingMode::kNone;
/// fp16 累加(QK^T / PV 累加器走 half;FlashInfer `use_fp16_qk_reduction`)。
/// **单一真源 = 构建期宏** `FP16_QK_REDUCTION_SUPPORTED`(Cargo feature
/// `fi-fp16acc` 在时 `build.rs` 给 FI 三个 TU 加该宏 + `-std=c++20`):宏在 ⇒ 模板参 true,
/// 宏不在 ⇒ false 且**不实例化**半精度分支(静态断言会拒)。两边永不错配。
///
/// 为什么这个档值得开(2026-11-02):消费级 GA10x 的 fp32 累加只有半速
/// ⇒ QK 换 half 累加 = 2× MMA 率;软max 也整条走 half2(`hexp2`/`hmax2`)。
/// 历史负结果(2026-11-01,0.6.18.post1)是**软件位运算转换**吃掉的(见
/// roadmap.local/26-11-01-marlin-w4a8-扫档定谳.md §7),本仓把
/// `flashinfer/fp16.h` 换成硬件 `cvt` shim 后重测。
#ifdef FP16_QK_REDUCTION_SUPPORTED
constexpr bool OWL_FP16_QK_REDUCTION = true;
#else
constexpr bool OWL_FP16_QK_REDUCTION = false;
#endif
constexpr MaskMode OWL_MASK_MODE = MaskMode::kCausal;

// ---------------------------------------------------------------------------
// 探针旋钮(旧 fork 版同名保留)
// ---------------------------------------------------------------------------
/// split-kv 开关(**缺省开**;`FI_SPLIT_KV=0` 关回历史口径)。
///
/// ⚠️ 2026-10-15 V1 定谳前的状态:本开关**形同虚设** —— 开与不开都错的,
/// 因为三处前提缺了/错了(全部实测,见 `crates/kernels/tests/fi_prefill_probe.rs`
/// 的 verify/decode 形状档):
///   ① plan 的 `kv_indptr` 我们传的是 **token 级**,而 plan 这套数组整体系
///      **page 级**(`kv_len_arr` → `num_chunks_kv` → 二分搜索的
///      `min_kv_chunk_size = 128/page`)⇒ split 档 plan 算 34 chunk、
///      核按 2912 token/chunk 算 2 ⇒ partial 行缩放与 `merge_indptr` 打架
///      ⇒ 除第 0 行全零(T=8/ctx3072:零值 43008/49152)。
///      分水岭 = `server/flashinfer.rs` 传页级 kv_indptr。
///   ② 尾部 CTA 掩码没接(plan 只在 split 档生成 `block_valid_mask`)。
///   ③ `partition_kv` 由 dispatcher 按 `tmp_v` 是否为空自行覆盖(我们那行
///      硬编码 `false` 其实被覆盖了,不影响;留着与 plan 同值更自明)。
/// 修好后实测(3090 Ti,fi_prefill_probe,host oracle 门 1e-2,全档 ≤5e-4):
///   | 形状 | 本开关=1 | =0 | XQA 同形状 |
///   |---|---|---|---|
///   | T=1/ctx=3072 | 0.030 ms | 0.126 | — |
///   | T=8/ctx=32768 | **0.249** | 3.604 | 1.541 |
///   | T=1/ctx=32768 | **0.118** | 1.264 | 0.910 |
///   | T=512/ctx=16384 | 5.393 | 5.394 | —(大 T 本就并行) |
/// ⇒ 小 T 形状收益 6–14×,大 T 中性;生产"尾块"面(T 很小、ctx 很长)是
/// 直接的净赚,**故缺省转正**。
static bool owl_fi_split_kv_enabled() {
  const char* e = getenv("FI_SPLIT_KV");
  if (e != nullptr && e[0] != '\0' && e[0] == '0') return false;
  return true;
}
/// KV 元素字节数(1 = e4m3 主池【生产】;2 = f16 池)。只喂 plan 的选瓦启发式。
static uint32_t owl_fi_kv_bytes() {
  const char* e = getenv("OWL_FI_KV_BYTES");
  if (e != nullptr && e[0] == '2') return 2;
  return 1;
}
/// **图档 plan**(P-5 前置;env `FI_CUDA_GRAPH`)。开启后 plan 按"图模式"定瓦:
/// `cta_tile_q` 取最坏情形、`padded_batch_size = max(2·SM/hkv, tiles)` ⇒
/// **尾部 CTA 恒存在**(小桶时远多于真 tile)⇒ 必须配 mask(见 `block_valid_mask`)。
static bool owl_fi_cuda_graph() {
  const char* e = getenv("FI_CUDA_GRAPH");
  return e != nullptr && e[0] != '\0' && e[0] != '0';
}
/// mask 开关(诊断/取证;`FI_NO_MASK=1` 关掉 mask —— 用来量"白跑的尾部 CTA")
static bool owl_fi_no_mask() {
  const char* e = getenv("FI_NO_MASK");
  return e != nullptr && e[0] != '\0' && e[0] != '0';
}

// ---------------------------------------------------------------------------
// 发射单发(模板桥;SAME_KV_STRIDES + HEAD_DIM_QK/VO)
// `static` ⇒ 内部链接:两个 TU 各自实例化自己那份(拆 TU 的收益就在这里)
// ---------------------------------------------------------------------------
template <bool SAME_KV_STRIDES, uint32_t CTA_TILE_Q, uint32_t HEAD_DIM, typename Params>
static cudaError_t owl_fi_launch(Params& params, OwlOut* tmp_v, float* tmp_s,
                                 cudaStream_t stream) {
  return BatchPrefillWithPagedKVCacheDispatched<SAME_KV_STRIDES, CTA_TILE_Q, HEAD_DIM, HEAD_DIM,
                                               OWL_POS_MODE, OWL_FP16_QK_REDUCTION, OWL_MASK_MODE,
                                               OwlFiAttention, Params>(
      params, tmp_v, tmp_s, /*enable_pdl=*/false, stream);
}

/// 按 plan 的 cta_tile_q + 运行期 hd 分派。
///
/// **编译面白名单(2026-12-06 编译提速)**:上游 `DISPATCH_*` 宏会把
/// `SAME_KV_STRIDES{2} × CTA_TILE_Q{128,64,32,16} × HEAD_DIM{64,128,256,512}`
/// = **32 套** FA2 模板体塞进**每条臂**的 TU(ptxas/cicc 分钟级,单 TU RSS >1 GB)。
/// owl 的生产形状只有两维需要:
///   * K/V **恒同布局** ⇒ `same_kv_strides` 恒 true(唯一调用点写死;false 分支从未进过执行面);
///   * `head_dim ∈ {128, 256}`(4B 塔 / 27B·0.8B;hd 64/512 无模型走 FI)。
/// ⇒ 只实例化 `4 × 1 × 1 = 4` 套/TU。实测 fp8 臂 136 s → 32 s、f16 臂 60 s → 23 s。
///
/// **不是静默降级**:越界一律响亮处置(日志 + 非零返回码),与上游 default 同律;
/// 需要新形状时**加一行白名单**(同时受这里和 `owl_fi_run_impl` 的返回码保护)。
template <typename Params>
static cudaError_t owl_fi_dispatch(Params& params, OwlOut* tmp_v, float* tmp_s,
                                   uint32_t cta_tile_q, int32_t head_dim, bool same_kv_strides,
                                   cudaStream_t stream) {
  if (!same_kv_strides) {
    // 唯一调用点写死 true ⇒ 走到这里 = ABI 被改过;绝不允许静默挑一条错臂
    OWL_LOG_ERROR("owl-fi", "[dispatch] same_kv_strides=false 未编入(白名单只有 true)");
    return cudaErrorNotSupported;
  }
  cudaError_t st = cudaErrorInvalidValue;
  DISPATCH_CTA_TILE_Q(cta_tile_q, CTA_TILE_Q, {
    switch (head_dim) {
      case 128:
        st = owl_fi_launch<true, CTA_TILE_Q, 128>(params, tmp_v, tmp_s, stream);
        break;
      case 256:
        st = owl_fi_launch<true, CTA_TILE_Q, 256>(params, tmp_v, tmp_s, stream);
        break;
      default:
        OWL_LOG_ERROR("owl-fi", "[dispatch] head_dim=%d 未编入(白名单 128/256)", (int)head_dim);
        st = cudaErrorNotSupported;
        break;
    }
  });
  return st;
}

// ---------------------------------------------------------------------------
// run 公共体:plan blob → params → 发射(两条臂只差 DTypeKV)
// ---------------------------------------------------------------------------
template <typename DTypeKV, typename DTypeQ = OwlQ>
static int owl_fi_run_impl(
    const void* q_ptr, const void* k_data, const void* v_data, void* out_ptr,
    int32_t* q_cu_seqlens, int32_t* indices, int32_t* indptr, int32_t* last_len,
    const int64_t* plan15, void* int_ws, size_t int_ws_size, void* float_ws,
    size_t float_ws_size, int32_t batch_size, int32_t num_qo_heads, int32_t num_kv_heads,
    int32_t head_dim, int32_t page_size, int32_t total_num_rows, int32_t window_left,
    float sm_scale, const void* block_valid_mask, cudaStream_t stream, const char* tag) {
  using ParamsType = BatchPrefillPagedParams<DTypeQ, DTypeKV, OwlOut, OwlId>;

  // plan blob(15×int64;字段序 = PrefillPlanInfo,两端同源)
  PrefillPlanInfo plan_info;
  std::vector<int64_t> vec(plan15, plan15 + 15);
  plan_info.FromVector(vec);
  if (plan_info.total_num_rows_offset >= (int64_t)int_ws_size ||
      plan_info.v_offset >= (int64_t)float_ws_size ||
      plan_info.s_offset >= (int64_t)float_ws_size) {
    return -201;  // workspace 越界(尺寸不足)
  }

  ParamsType params;  // 上游结构体 = 默认构造 + 逐字段赋值
  params.q = (DTypeQ*)q_ptr;
  params.paged_kv = paged_kv_t<DTypeKV, OwlId>(
      (uint32_t)num_kv_heads, (uint32_t)page_size, (uint32_t)head_dim, (uint32_t)batch_size,
      QKVLayout::kNHD, (DTypeKV*)k_data, (DTypeKV*)v_data, indices, indptr, last_len,
      /*rope_pos_offset=*/nullptr);
  params.maybe_custom_mask = nullptr;
  params.q_indptr = q_cu_seqlens;  // varlen:q 行端点 [0, T]
  params.maybe_mask_indptr = nullptr;
  params.maybe_q_rope_offset = nullptr;
  params.o = (OwlOut*)out_ptr;
  params.lse = nullptr;
  params.maybe_alibi_slopes = nullptr;
  params.group_size = uint_fastdiv((uint32_t)(num_qo_heads / num_kv_heads));
  params.num_qo_heads = (uint32_t)num_qo_heads;
  params.q_stride_n = (OwlId)(num_qo_heads * head_dim);
  params.q_stride_h = (OwlId)head_dim;
  // **滑窗**(2026-12-03 从 ABI 透传;此前硬编码 -1):上游语义 =
  // `window_left` 是“可见 token 数 − 1”(−1 = 关)。核内用它算
  // `kv_start_idx`(chunk 起点右移)与 `window_iteration`(掩码起点),因此
  // plan 也必须拿同一个值(`effective_kv_len = min(window_left+cta_tile_q, kv_len)`)。
  params.window_left = window_left;
  params.logits_soft_cap = 0.f;
  params.sm_scale = sm_scale;
  params.rope_rcp_scale = 0.f;
  params.rope_rcp_theta = 0.f;
  // plan 产出的调度表(int ws)
  params.request_indices =
      GetPtrFromBaseOffset<OwlId>(int_ws, plan_info.request_indices_offset);
  params.qo_tile_indices = GetPtrFromBaseOffset<OwlId>(int_ws, plan_info.qo_tile_indices_offset);
  params.kv_tile_indices = GetPtrFromBaseOffset<OwlId>(int_ws, plan_info.kv_tile_indices_offset);
  params.o_indptr = GetPtrFromBaseOffset<OwlId>(int_ws, plan_info.o_indptr_offset);
  params.kv_chunk_size_ptr =
      GetPtrFromBaseOffset<OwlId>(int_ws, plan_info.kv_chunk_size_ptr_offset);
  params.merge_indptr = nullptr;
  // **P-5:尾部 CTA 掩码**(2026-10-15)。图档 plan 的 `padded_batch_size` 可为
  // `max(2·SM/hkv, tiles)` ⇒ 尾部 CTA 远超真 tile 数;不掩码时它们读 plan 表
  // 的**残留表项**(行为取决于上一次 plan 写了什么 —— 静默,不是不变量)。
  // 掩码内容(`i < tiles`)由 Rust 侧按 plan15 算好并在**窗外**上传一次
  // (桶级静态;`q_cu=[0,t_pad]` 常量 ⇒ mask 不随 chunk 变)。
  // `FI_NO_MASK=1` = 取证档(量白跑成本;真行仍不应被写坏 —— 见探针)。
  params.block_valid_mask = owl_fi_no_mask() ? nullptr : (bool*)block_valid_mask;
  params.max_total_num_rows = (uint32_t)plan_info.total_num_rows;
  // merge 核的 `seq_len_ptr` 允许为空:空则回退到 `max_seq_len`。
  // eager 档 `max_total_num_rows` 就是真实 T(graph 档才需要 plan 的设备槽,
  // 因为上界是 padded max)。旧实现无条件置空也能走通 merge;真正的坑在 mask。
  if (plan_info.split_kv && plan_info.enable_cuda_graph) {
    params.total_num_rows =
        GetPtrFromBaseOffset<uint32_t>(int_ws, plan_info.total_num_rows_offset);
  } else {
    params.total_num_rows = nullptr;
  }
  params.padded_batch_size = (uint32_t)plan_info.padded_batch_size;
  // ⚠️ **partition_kv 必须 = plan 的 split_kv**(2026-10-15 V1 定谳):
  // 上游 `include/` 从不设本字段(调用方责任),而核内三处都拿它分叉:
  //   max_chunk_size / chunk_start / chunk_end(是否按 kv_tile_idx 切 KV)
  //   与 `o_ptr_base`(partial 写 tmp_v 还是写 o)。
  // 调度表只决定"发射多少个 kv_tile 项",核要不要真分块由本字段定。
  params.partition_kv = plan_info.split_kv;
  if (plan_info.split_kv) {
    params.merge_indptr = GetPtrFromBaseOffset<OwlId>(int_ws, plan_info.merge_indptr_offset);
    // ⚠️ 0.7.2 起 mask 只在 **graph 档**分配;eager split 的
    // `padded_batch_size == new_batch_size`(无尾部 CTA),不需要 mask。
    // 旧代码无条件读 offset=0 ⇒ 把 request_indices 当 bool mask,首字节 0
    // ⇒ 所有 CTA 被 guard 掉 ⇒ 输出全零(2026-11-01 实测)。
    if (plan_info.enable_cuda_graph) {
      params.block_valid_mask =
          GetPtrFromBaseOffset<bool>(int_ws, plan_info.block_valid_mask_offset);
    } else {
      params.block_valid_mask = nullptr;
    }
  }

  OwlOut* tmp_v = nullptr;
  float* tmp_s = nullptr;
  if (plan_info.split_kv) {
    tmp_v = GetPtrFromBaseOffset<OwlOut>(float_ws, plan_info.v_offset);
    tmp_s = GetPtrFromBaseOffset<float>(float_ws, plan_info.s_offset);
  }

  // 诊断面:可见性由日志门决定(level=debug 或 tag `owl-fi` 白名单);
  // 2026-10-21 起 `[probes] fi_debug` / `FI_DEBUG` env 双开关退役。
  OWL_LOG_DEBUG("owl-fi",
                "[%s] hd=%d page=%d T=%d hq=%d hkv=%d split=%d cta=%lld padded=%lld "
                "mask=%s graph=%d",
                tag, head_dim, page_size, total_num_rows, num_qo_heads, num_kv_heads,
                (int)plan_info.split_kv, (long long)plan_info.cta_tile_q,
                (long long)plan_info.padded_batch_size,
                params.block_valid_mask ? "on" : "off", (int)owl_fi_cuda_graph());
  return (int)owl_fi_dispatch(params, tmp_v, tmp_s, (uint32_t)plan_info.cta_tile_q, head_dim,
                              /*same_kv_strides=*/true, stream);
}
