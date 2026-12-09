# vendored:s**head 版 int8-MMA MMQ**(W-2f;设计 §二十二)

> 本目录是第三方代码(MIT,见 `LICENSE`)。上游 =
> 本机 `packages/llama.cpp` fork(即 §21 剖析的那个二进制之源码树)。
>
> **五处登记补丁**(P1/P2 2026-10-19 W-2f;P2b 2026-10-21 越界读;P4 2026-11-30 J8/J256;判据 = 门全部绿):
>
> | # | 文件 | 改动 | 原因 |
> |---|---|---|---|
> | P1 | `mmq.cuh` | `mul_mat_q`:`__launch_bounds__(…) static __global__` → `static __device__ __forceinline__` | fatbin 只出**设备码**(宿主函数永不执行)⇒ 入口必须由本仓 `extern "C" __global__` wrapper 提供;`launch_bounds(256,1)` 搬到 wrapper |
> | P2 | `mmq.cuh` | 内核 + `mul_mat_q_process_tile` + `write_back_{mma,dp4a}` 的 `dst`:`float*` → `__half*`(+`__float2half`),fixup 分支强转 | 本仓输出 f16 `[m,n]` 行主序,与上游 `dst[col*stride+row]` 布局逐位相同 ⇒ 省 f32 中间缓冲 |
> | **P2b** | `mmq.cuh` | `mul_mat_q_process_tile`:`tile_y` 装载循环的 `by0[l]` 加 `l < J*MMQ_TILE_Y_K` 守卫(循环按 `nthreads` 取整,J=8/16 时越 896/768 B);超界格写 0 | 本仓 y 是**精确尺寸**的独立缓冲(非上游大 arena)⇒ 末 k 块读出缓冲尾。短 ctx 时落进同段 slab 无害;**长 ctx / 虚拟化档分配布局一变就踩未映射页 ⇒ CUDA 700 + 上下文毒化**(compute-sanitizer 实证,2026-10-21) |
> | P3 | (无) | StreamK 取上游"tiles 效率 ≥90%"形态(一维 `grid=ntiles`、`tmp_fixup=nullptr`) | 零 fixup 核、零新机制 |
| **P5** | `mmq-config-ampere.cuh` | IQ4_XS / Q4_K 的 **J=48 / 72 / 136 / 208 四档**（48 改值；72/136/208 是新增空档） `stream_k` 由 `true` 改 **`false`**（72、136 是表里空档，新增行） | `mul_mat_q` 的 **MoE 分支**（`ids_dst` + `expert_bounds`，`mmq.cuh:1021`）只在 `!stream_k` 时编译；而本仓 MMQ 分派（`mmq2_j`）**只产 8/16/64/128/256，永不选 48** ⇒ 这处改动对 dense 路径零影响，换来专家 GEMM 能复用 llama.cpp 自己的"按专家精确行区间 + 权重槽基址 + 输出散射"MMA 通路（2026-12-13 W3；prefill 专家 1239→546 ms） |
| ~~P5c~~ | `mmq-config-ampere.cuh` | 曾试 IQ4_XS 的 **J=104 / 176** 加密空档 | **已撤**：生产 nsys 实测加密到 5 档无额外收益（gate/up 82.0 ms vs 3 档 81.3），且配置表缺档会静默落兜底（结果错值，由 `only-c100` 用例抓到）（2026-12-13 W14） |
| **P7** | （本目录零改动） | `cu/gguf/gguf_expert_mmq_jt.cu` **派生**自 `mmq.cuh:1001-1062` 的 `!stream_k` 分支：照抄 offset/ids/tile 调用，把 `jt = blockIdx.y` 换成设备侧 `for (jt…)` 循环 | 专家 GEMM 的 `grid.y` 只能按 `ceil(m_pad/J)` 铺，而每专家只有 `entries/slots` 行 ⇒ 327k CTA 里只有 4k 有活（**3.2/3.4 ms 每发全是空 CTA 调度价**）。改成 `grid=(rows/I,1,slots)` 后空 CTA 归零：q4k 137.4→50.8 ms、iq4xs 117.7→96.3 ms（2026-12-13 W6）。**改的是我们的文件，vendor2 一字未动** |
| **P8** | `mmq.cuh` | `mul_mat_q` 末尾加 `const int * tile_tab = nullptr`；`!stream_k` 分支的 tile 索引改成 `it = tile_tab ? tile_tab[blockIdx.x] : blockIdx.x` | 多矩阵扁平档（`owl_mmq2_mm_*`）：一个 CTA = 一条 (矩阵, tile)，由设备表给 ⇒ 一张发内可混不同 n/k 的矩阵，**铺满 SM 而不产生空 CTA**。默认 `nullptr` ⇒ 单矩阵档与上游逐指令同（2026-12-13 W22；动机 = verify 里 `shexp 512×2048` 只有 8 CTA / 65 GB/s） |
| **P4** | `mmq-config-ampere.cuh` | J=8 档 `256,1,128,8` → `128,2,64,8`（I=64 / 128 线程 / occupancy 2）；新增 IQ4_XS/IQ3_S/IQ3_XXS/Q3_K/IQ2_S/IQ2_XS 的 J=256 行（I=128 / 256 线程 / occupancy 1） | J=8 小 m 档铺满 SM（2026-11-30 复位）；J=256 把 2048 chunk 的反量化 16→8 次/m-tile（113k prefill 1186→均值1266 t/s）。J64/J128 原行未动 |
>
> 其余逐字未改。

| 项 | 值 |
|---|---|
| 仓库 | `packages/llama.cpp`(llama.cpp fork) |
| commit | `dfcf18193`(2026-09-13,"G7-③-capture …") |
| 二进制对照 | `packages/llama.cpp/build-master2/bin/`(`libggml-cuda.so.0.23.0`) |

## 为什么是这一版而不复用 `../vendor/`(§十八)

`../vendor/mmq.cu` = `repos/llama.cpp@1b1e27cb49`(2024-05)**同代**版:它的
`vecdotq.cuh` **一条 `mma` 指令都没有**(所谓 tensor cores 只改 tile 配置),
dp4a 档 27B prefill 实测 557 t/s。本目录这版才走 `mma.sync.m16n8k16.s8`
(sm80+ int8 张量核)⇒ 同机 103 TFLOPS 等效(§21.1),**1.53× 于本仓 cuBLAS 臂**。

## 文件

| 文件 | 说明 |
|---|---|
| `mmq.cu` | 唯一入口 TU(`ggml_cuda_mul_mat_q_switch_type` + `ggml_cuda_op_mul_mat_q`) |
| `mmq.cuh` | 内核 `mul_mat_q<type, J, fallback>` + 配置表(设备侧 constexpr)+ `mul_mat_q_case` |
| `mmq-load-tiles.cuh` / `mmq-vec-dot.cuh` / `vecdotq.cuh` / `mma.cuh` | 逐型装载 / 点积 / int8-mma 原语 |
| `mmq-config-*.cuh` | 逐架构配置表(我们只用 `ampere`) |
| `common.cuh` + `ggml-*.h` + `gguf.h` + `ggml-common.h` | 依赖头(vendored 副本,勿与仓内 `../vendor/ggml-common.h` 混用:两代块布局同,但 `ggml_type` 词表不同) |
| `vendors/` | 上游的 cuda/hip/musa 小头 |
| `mmid.cuh` / `quantize.cuh` | `mmq.cu` 的直系依赖(`quantize_mmq_q8_1` 的声明;实现在上游 `quantize.cu`,**尚未 vendoring** —— 接线时要补) |

## 已验证(2026-10-19,**零补丁编过**)

```bash
# ① 独立 TU(只需一个 -I):
nvcc -DGGML_CUDA_USE_GRAPHS -I<vendor2> -O3 -std=c++17 \
     "--generate-code=arch=compute_86,code=[sm_86]" -use_fast_math -extended-lambda \
     -x cu -c mmq.cu -o /tmp/mmq_v2.o            # ⇒ 214 KB .o

# ② 本仓 build.rs 的旗标(经 `../gguf_mmq2.cu` 的 `#include "vendor2/mmq.cu"`):
nvcc -fatbin -O3 -std=c++17 --expt-relaxed-constexpr \
     "-gencode" "arch=compute_86,code=sm_86" ../gguf_mmq2.cu -o /tmp/mmq2.fatbin  # ⇒ OK
```

## 接线清单(设计 §22.3;**接线前本目录对现役路径零影响**)

1. `quantize.cu` 的 `quantize_mmq_q8_1`(→ `block_q8_1_mmq`,144 B)+ owl 侧新激活
   量化核(DS 布局按型:Q4_K/Q5_K = DS4,Q6_K/Q8_0 = D4);
2. `gguf_mmq2.cu` 里的 `extern "C" owl_gguf_mmq2_<ty>`(填 `mmq_args` + 选
   `J = min(m,512)` 向下对齐 8 + `fallback = (n%128 != 0)`),`stream_k` 强制 false;
3. `cudaFuncSetAttribute`(动态 smem)**boot 期**一次性预置(H2:捕获期禁);
4. 分派 + 门 + std 验收(见 §22.3 的 7 件表)。
