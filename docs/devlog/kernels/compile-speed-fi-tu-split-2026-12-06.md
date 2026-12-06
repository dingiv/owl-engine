# FlashInfer/FA2 编译提速：模板塔白名单 + 按 head_dim 拆 TU（2026-12-06）

> 症状：**改任何 FI 头都要等 3 分钟以上**，其中 `owl_fi_attention_fp8.cu` 单 TU
> 183 s / 1.28 GB RSS（生产档 `fi-fp16acc` + `fi-fp16pv`，sm_86），ptxas/cicc
> 长尾。本文记录定帧、改法与实测（全部本机 3090 Ti / nvcc 13.2 / `-O3`）。

## 1. 定帧：不是「ptxas 慢」，是**每条臂 32 套模板**

`cu/flashinfer/include/flashinfer/utils.cuh` 的两个上游宏按**运行期值**切编译期常量：

```
DISPATCH_CTA_TILE_Q : {128, 64, 32, 16}          ← 4
DISPATCH_HEAD_DIM   : {64, 128, 256, 512}        ← 4
owl_fi_dispatch     : SAME_KV_STRIDES{true,false} ← 2
```

⇒ 每个 TU 实例化 **4×4×2 = 32 套** `BatchPrefillWithPagedKVCacheDispatched<...>`；
FI 有 3 条臂（f16 / e4m3-KV / e4m3-Q），共 **96 套**。owl 的真实形状只有：

* K/V **恒同布局** ⇒ `same_kv_strides` 恒 true（`owl_fi_run_impl` 唯一调用点写死）；
* `head_dim ∈ {128, 256}`（4B 塔 / 27B·0.8B；hd 64/512 无模型走 FI）。

⇒ 白名单收紧到 **4×1×1 = 4 套/TU**（8 倍削减）。**不是静默降级**：越界在
`owl_fi_dispatch` 里 `OWL_LOG_ERROR` + `cudaErrorNotSupported` 上抛。
要加形状 = 在 switch 里加一行（并同步本文的实测表）。

## 2. 拆 TU：FA2 的 head_dim 分支独立成臂

`cu/flash_attn/owl_fa2.cu` 原来一个 TU 同时实例化 `run_mha_fwd_hdim64` +
`run_mha_fwd_hdim96`（50.6 s / 4.3 GB）。拆成：

| 文件 | 内容 | 编译 |
|---|---|---|
| `owl_fa2.cu` | 只校验 + 按 `head_dim ∈ {64,72}` 路由，**不 include vendor 头** | 0.9 s |
| `owl_fa2_hd64.cu` | 只实例化 hdim64 | 33.7 s |
| `owl_fa2_hd96.cu` | 只实例化 hdim96 | 33.9 s |
| `owl_fa2_common.h` | 共享骨架（校验 + `Flash_fwd_params` 填充） | — |
| `owl_fa2_abi.h` | 三个 `extern "C"` 原型（调度 TU 用，零 vendor 头） | — |

两臂并行 ⇒ 墙钟 50.6 → 33.9 s（CPU 50.6 → 68.5 s，用核换墙钟）。
ABI 逐字未变（`owl_fa2_varlen_fwd_f16` 名字/签名不动）。

## 3. 实测（生产 flag：`-O3 -std=c++20 -arch=sm_86 -DOWL_FP16_PV=1 -DFP16_QK_REDUCTION_SUPPORTED`）

| TU | 改前 | 改后 | RSS 改前→改后 |
|---|---|---|---|
| `owl_fi_attention.cu`（f16 臂） | 67.3 s | 26.9 s | 735 → 599 MB |
| **`owl_fi_attention_fp8.cu`** | **183.7 s** | **35.0 s** | **1278 → 577 MB** |
| `owl_fi_attn_ragged.cu` | 14.4 s | 15.1 s | 547 MB |
| `owl_fa2*.cu`（FA2） | 50.6 s | 0.9 + 33.7∥33.9 s | 4371 → 2800/3120 MB |

**FI+FA2 阶段墙钟：183.7 s → ~35 s（5.2×）**；CPU 时间 316 s → 144 s。
build.rs 的 `parallel_for` 线程数不变（缺省 min(nproc,8)）。

## 4. 验收

* `cargo build --release -p server`（缺省 features = sm_86 + `fi-fp16acc` + `fi-fp16pv`）
  → 绿，日志 `built libowl_flashinfer.a from source (in-tree FI 3 TU + vLLM FA2 3 TU)`。
* `nm` 导出面：`owl_fi_prefill_{run,run_fp8kv,plan,plan2}` / `owl_fi_attn_ragged_*` /
  `owl_fi_dequant_fp8_to_f16` / `owl_fa2_varlen_fwd_f16{,_hd64,_hd96}` —— 齐全
  （`run_fp8mma` 只在 sm89+ 编，本档缺席属预期）。
* `cargo test --release -p owl-kernels --features device,flashinfer,fi-fp16acc,fi-fp16pv,arch-sm86 --test fi_prefill_probe`
  （`OWL_TEST_DEVICE=41:00.0`）→ **5/5 绿**（含 host oracle 数值门 ≤1e-2、split-kv 档）。
* 真机 e2e（2×3080 TP2 Hemmingway 档，vision on）：文本 512/1024 正常，
  截图请求答对内容 ⇒ FA2 拆臂后的视觉注意力路径可用。
* 运行时无行为变化：本次只改**编进哪些实例**与**TU 边界**；被用到的臂代码逐字未动。

## 5. 零回撤实证（2026-12-06，双 3080 / 3090 Ti）

**单元级（同一张 3090 Ti 41:00，两份预编探针二进制，交替 base→new→base）**

| 形状 | 基线 ms/call | 新版 ms/call | max\|FI−host\| |
|---|---|---|---|---|
| T=1 ctx=3072 | 0.025 | 0.025 | 0.005528（两边一致到 7 位） |
| T=8 ctx=3072 | 0.035 | 0.035 | 0.009473（一致） |
| T=1 ctx=53 | 0.009 | 0.009 | 0.005567（一致） |

⇒ 不只是"接近"：**算术逐位相同**，耗时逐档相同。

**端到端（双 3080 TP2，Hemmingway 档，512/2048 × 2 轮；每臂全新进程）**

| 臂 | 512 prefill (t/s) | 2048 prefill | decode (t/s) | TTFT |
|---|---|---|---|---|
| base（第 2 次） | 1312 / 1310 | 10317 / 10256 | 88 / 108 | 392 / 200 ms |
| new（第 1 次） | 1314 / 1339 | 10284 / 10306 | 90 / 108 | 391 / 201 ms |
| new（第 2 次） | 1315 / 1331 | 10639 / 10593 | 90 / 108 | 392 / 196 ms |

噪声内（±3%）。base 首次进程出现过一轮 136 t/s 的暴跌 —— 是**基线自身**的首会话
暖机现象（同进程第二轮即回落、换进程立刻恢复 1312），与新代码无关。

**FA2 视觉臂**：6 个核 SASS 指令数逐一相同（3 个逐字节相同，另 3 个仅寄存器编号差异）；
vision 请求延迟 base 1.14/0.95/1.11 s vs new 1.01/1.14/0.91 s（噪声内，大头是图像预处理）。

## 6. 下一步（可选，未做）

* FA2 两臂各 34 s 现在是新墙钟；`run_mha_fwd_hdim96` 本身是单实例化，除非裁
  vendor 的 kblock 变体，否则不再降。
* `ragged`（视觉，15 s）与 FI 三臂可继续按 head_dim 拆（收益 < 5 s，暂不值）。
* 若将来出现 hd 64/512 的 FI 模型：加白名单一行 + 本文表格补测。
