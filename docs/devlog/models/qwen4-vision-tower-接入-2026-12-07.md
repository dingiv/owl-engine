# Qwen4 视觉塔接入（第一刀：装配 + 装载 + 注入 + m-RoPE）— 2026-12-07

> 工作树 `packages/owl-worktrees/qwen4-35b-a3b`，分支 `feat/qwen4-35b-a3b`（基线 82a652d4）。
> 本文只记**接线**；塔的数值面复用 Qwen3.5-VL 的既有金标（`layers/vision.rs` 的 t1/blk 门）。
> 改动**未提交**。

## 0. 一句话

Qwen4 现在可以 `[vision] enabled = true`：装载器把检查点自带的 `model.visual.*`
（BF16，27 层，out_hidden 2048）按 TP 切片装进 `VisionTower`，挂成引擎的
`boot.vlm`；文本主干在 embed 之后按 `image_token_id`(=248056) 散射塔输出，
prefill 的 m-RoPE 表（`[11,11,10]` interleaved，rotary 64）走整轮表 + 绝对行号。

## 1. 事实面（config.json 直读，零手抄）

| 项 | 值 |
|---|---|
| `vision_config` | `qwen4_moe_vision` · depth 27 · hidden 1152 · heads 16 · inter 4304 · num_pos 2304 · patch 16 · merge 2 · temporal 2 · out_hidden **2048** · `gelu_pytorch_tanh` · `deepstack_visual_indexes = []` |
| 占位 token | image **248056** / video 248057 / vision_start 248053 / vision_end 248054 |
| 文本 m-RoPE | `mrope_section = [11,11,10]`、`mrope_interleaved = true`、`partial_rotary_factor = 0.25`（head_dim 256 → rotary 64 → half 32） |
| 塔权重 dtype | FP8 与 AWQ-INT4 两个检查点都是 **BF16**（333 键，`model.visual.*`） |

## 2. 改了什么

| 文件 | 改动 |
|---|---|
| `crates/models/src/vlm/mod.rs` | `text_spec: Option<ModelSpec>`（Qwen4 没有 `intermediate_size`，构不出 `ModelSpec`）；`Vlm` 增加 `hidden` 字段与 `model: Option<Arc<Model>>`（**塔档** = 主干由引擎持有）；新增 `Vlm::from_tower`、`VlmCfg::from_qwen4`（三处互证：塔宽=文本 hidden / 段和=half / 占位 token 在场；`mrope_interleaved=false` 响亮拒）；`chunk_tables` 改**整轮表 + 绝对行号** |
| `crates/models/src/layers/qwen4.rs` | `vlm_inject`：embed 之后、4 流复制之前 `image_scatter`（HF `masked_scatter` 同位） |
| `crates/models/src/layers/rope.rs` | `forward_q/forward_k(_dim)` 增加 `ctx` 参数，表源统一走 `cos_sin_of(ctx)`（vlm_rope 注入优先，纯文本回落静态 1D 表，逐元素同） |
| `crates/models/src/layers/qwen4_qsa.rs` | 全部 rope 调用改 ctx 口径；indexer **压缩键**的 RoPE 表同源（`cos_sin_of`） |
| `crates/engine/src/loader.rs` | `load_qwen4_*`：去掉 vision 硬拒；`[vision] enabled` 时装塔（`SafeTensorsSource::open_dir_allow_metadata` + `load_component`，与主干同 `(slice_id, shard)`），`LoadedModel.vlm = Some(Vlm::from_tower(..))` |
| `crates/engine/src/exec/prefill_chunk.rs` | `chunk_tables` 返回整轮表 ⇒ 只改调用形态（`with_vlm_rope` 借引用） |
| `profiles/qwen4-*.toml` | `[vision]` 段加说明；**默认仍 false**（数值面只过了冒烟门） |
| `crates/models/src/layers/vision.rs` | 新增 `qwen4_tower_smoke_gpu` 门 |
| `crates/engine/src/tests_qwen4.rs` | 新增 `gpu_qwen4_vision_e2e`（端到端：纯色 / 双图 / 空间半图）+ `solid_image` / `split_image` 合成器 |
| `crates/engine/src/mem/expert_pool.rs` | **修存量 bug**：FP8 paged 的 scale 槽 seed 把 `k` 乘了两次（`slot_staging(.., kgs*4, k, ..)`，`kgs` 已含 k）⇒ TP1 首次 boot 即 `htod 越界`（块 16 KiB、暂存 1 MiB）。改为单 expert 字节数 `sr*sc*4` / `dr*dc*4` |

## 3. 两个关键决定

1. **`Vlm` 拆"整装档/塔档"而不是复制一个 Qwen4 专用类型**：引擎只用
   `cfg()/hidden()/tower_inputs/tower_forward/inputs_with_positions`，文本主干
   句柄在引擎侧本来就有（`boot.model`）。`Vlm` 的 `model_*` / `text_logits`
   在塔档上**响亮拒/毒化**，不静默。
2. **m-RoPE 表 = 整轮表 + 绝对行号**（旧口径 = 每 chunk 切片 + 局部行号）：
   Qwen4 indexer 的压缩键按 **group 首 token 的绝对行号**做 RoPE，跨 chunk 的
   group 首 token 落在上一块 ⇒ 局部表里没有那一行。整轮表让两类行号落到同一
   张表上；设备字节总量不变（chunk 切片之和 = L 行），而且 `VlmRequest::bind`
   本来就是整轮表口径（两处从此同律）。

## 4. 装载期坑（同目录）

- `detect()` 会把 Qwen4-FP8 目录判成 **pack-quantized 半套**：目录里有一枚
  `model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale`。
  ⇒ 视觉段显式声明源族。
- 同一目录带 PLE 的 **I64** 偏移表 ⇒ `SafeTensorsSource::open_dir` 拒；必须
  `open_dir_allow_metadata`（I64/BOOL 不进索引）。

## 5. 验证

### 5.1 塔冒烟（无 LM）

```
OWL_TEST_DEVICE=41:00.0 OWL_QWEN4_FP8=<Qwen4-35B-A3B-FP8> \
  cargo test -p owl-models --lib qwen4_tower_smoke_gpu -- --nocapture
```
`grid=(1,4,6)` → `merged [6, 2048]`，逐元素有限，`max|·| = 0.4758`；
`Vlm::inputs` 占位行号 = 0..5、`cos [6,32]`。

### 5.2 端到端（真权重 + 合成图，LM 回答）

```
OWL_QWEN4_FP8=<dir> OWL_QWEN4_TP_DEV_A=41:00.0 [OWL_QWEN4_TP_DEV_B=42:00.0] \
  [OWL_QWEN4_PAGED=64] [OWL_QWEN4_KV=int8] \
  cargo test -p owl-engine --lib gpu_qwen4_vision_e2e -- --nocapture
```

判据：**8 个纯色**各问 "dominant color"（同义/十六进制算命中，≥6/8）+
**双图**（红+蓝按序，25 tok）+ **空间**（8×8 patch 左右/上下分半，4 问，≥3/4）+
**纯文本对照**（同问无图，只打印）。

| 档 | 颜色 | 双图 | 空间 | 对照(无图) |
|---|---|---|---|---|
| TP2 · FP8 · f16 KV（PLE=on） | 8/8 | red, blue ✓ | 4/4 | Green |
| TP2 · FP8 · **INT8 KV** | 8/8 | red, blue ✓ | 4/4 | Brown |
| TP1 · FP8 · paged K=64（单 3090） | 8/8 | red, blue ✓ | 4/4 | Purple |
| TP1 · **AWQ-INT4** · paged K=64（单 3080 20G） | 8/8 | red, blue ✓ | 4/4 | Brown |

关键观察：
- 纯色命名在四档全对 ⇒ 塔/散射/m-RoPE/LM 全链路成立；
- **空间 4/4** ⇒ patch 序、pos-embed 4-tap、axial rope、`image_pad` 行号都对
  （纯色测试证明不了空间映射，这条才是布局判据）；
- 双图按序命名 ⇒ 多 run/多 grid/`mrope_position_deltas` 分段正确；
- 无图对照稳定编一个颜色（Green/Brown/Purple）⇒ 有图答案确实来自图；
- INT8 KV 档会答 `#aqua` / `#FFFFFF`（语义对、词形不同）—— 判据已含十六进制。

## 6. 现状 / 下一步

1. profiles 的 `[vision] enabled` **默认仍 false**（装载/语义面已验证，但按
   "默认不变" 纪律不擅自翻档）；要图就翻 true。
2. 数值对拍（塔 vs HF `qwen4_exp`）仍未做；端到端语义门已覆盖布局正确性。
3. ~~真图预处理（`preprocessor_config.json` → `VlmImage`）与 HTTP 面未验~~
   → **§8 已验**（2026-12-07 晚：预处理契约读检查点 + `vision-real` 3/3 +
   agent 端到端 9/9）；本文 e2e 门仍直接给 `pixel_values`（那是塔的门）。
4. 已知红门（与本刀无关）：`crates/engine/tests/qwen4_paged_{bench,bitexact}.rs`
   的 `load_qwen4_paged` 仍是 3 参旧签名（HEAD 即编译红）；
   `owl-models` 三条 `vlm::tests` 因工作树路径解析不到 `Qwen3.5-4B` 而红。
5. TP1 全驻留 FP8 在 24G 卡上仍撞 `vram_budget`（HEAD 既有，`git stash` A/B
   已证）；单卡请用 `OWL_QWEN4_PAGED=<K>`（本门实测 K=64）。

## 7. 性能（2026-12-07 第二刀）

### 7.1 测法与工具（内置性能框架）

```
OWL_TEST_DEVICE=41:00.0 OWL_QWEN4_FP8=<dir> [OWL_GPU_PROF=1] \
  cargo test -p owl-models --lib qwen4_tower_perf_gpu -- --nocapture
```
- `OWL_GPU_PROF=1` ⇒ 逐核设备时入 metrics `gpu.<核名>`；测试用
  `mark_epoch` + `collect_since_epoch` 出**单轮分账**（本门打印 top-16）。
- 引擎侧新增指标 **`vlm.tower`**（每张**新图**一次；缓存命中的图不计），
  e2e 门会打印 `n/avg/p50/max`。
- 塔分相：`tower_inputs`（host 表）→ `eval_ops_scoped_env` → dtoh 各计一段。

### 7.2 实测（3520 patch = 1280×704 / patch16，单 3090）

| 段 | 时间/轮 | 占比 | 备注 |
|---|---|---|---|
| cuBLAS GEMM（111 发） | **48.7 ms** | 47.7% | 2.97 TFLOP ⇒ 61 TFLOPS ≈ 3090 fp16 峰值 86% |
| FlashInfer 非因果 varlen（27 发） | **32.4 ms** | 31.7% | 1.55 TFLOP ⇒ 48 TFLOPS（hd=72） |
| bias_add（111 发） | 7.0 ms | 6.9% | 纯带宽（760 GB/s ≈ 峰值），只能靠 epilogue 融合 |
| LN/add/gelu/rope/narrow | ~12.2 ms | 12.0% | narrow 3.1 / LN 2.9 / gelu 2.8 / add 2.6 / rope 2.4 |
| pos_embed + merger gelu | 0.1 ms | 0.1% | |
| **Σ核时** | **≈102 ms** | | 与 scoped eval 墙钟 101 ms 吻合（大图 = GPU 界） |

**host 底噪**：400 节点空算链 = 39.3 ms ⇒ **98 µs/节点**；其中 alloc RTT
26.5 µs、launch RTT ≈ 65 µs（actor 请求/应答各一次）。⇒ 小/中图是 **host 界**：
64 patch 的塔墙钟 58 ms，其中 GPU 只有 ~2 ms。这条与"文本走图"的路线同因：
eager 每节点两次同步往返。

### 7.3 已落地优化：塔**每 rank 完整复制**（去掉 TP 切分与 AR）

TP 切塔的每层 3 次行并行 AR（proj / fc2 / merger，8 MB 级）在 3520 patch 上
≈ 50 ms，**大于**"头/MLP 减半"省下的算力。改为每 rank 装全量塔（0.75 GiB/rank，
零 AR），塔的求值按**塔自己的 TP world** 取 `tp`（复制档 = `None`；27B/Holo
仍是切分档 ⇒ 照旧注入 `tp`）。

| 档（3520 patch，引擎路径） | 塔 p50 | 塔 avg |
|---|---|---|
| 优化前（TP2 切塔 + AR） | 165.5 ms | 185.9 ms |
| **优化后（TP2 复制，无 AR）** | **118.1 ms（−29%）** | **137.9 ms（−26%）** |
| 单卡 TP1（本来就复制） | ~91–101 ms | ~118 ms |

正确性：48×80 图 8 色命名 7/8（cyan 答题跑成检测 JSON，词形问题）、空间 4/4、
双图按序 ✓；8×8 图 8/8。

### 7.4 已落地优化②：bias 进 GEMM epilogue（cuBLASLt BIAS，2026-12-07）

**接线**（新 foreign 核 `cublas_gemm_f16_bias`，槽序
`[a, b, bias, out, m, k, n, nt]`）：

| 文件 | 改动 |
|---|---|
| `crates/kernels/src/family/cublas.rs` | `CublasLt`：句柄 + **按 `(m,k,n,nt)` 缓存**的布局/操作描述符与启发式 algo（FIFO 64；`AlgoGetHeuristic` 是 host 搜索，不能逐发做）；`cublasLtMatmul` 带 `EPILOGUE_BIAS` + 逐发 `BIAS_POINTER` |
| `crates/kernels/src/server/cublas.rs` | runtime 增 `lt` 句柄 + **32 MiB Lt 专用工作区**（4 MiB 会砍掉好 algo：3520 patch 实测 509 → 437 µs/发） |
| `crates/kernels/src/ops/cublas.rs` / `client/cublas.rs` | 声明表 + `parse_gemm_bias`（两把锁表同批登记） |
| `crates/models/src/{ops,tensor}.rs` | `Op::MatmulNtBias` + `lower_gemm_bias` + `TensorOps::matmul_nt_bias`（bias 形状 = `[n_out]`，dtype 必须同） |
| `crates/models/src/interpreters/eval.rs` | matmul 臂扩展：bias 臂只接 F16（非 F16 = 结构化拒） |
| `crates/models/src/reference.rs` | CPU 参考面 = `matmul_nt + bias_add`（同语义两步） |
| `crates/models/src/layers/vision.rs` | `linear_bias()` 唯一发射点：**复制档（world=1）走 fused epilogue；TP 切分档保持 matmul→AR→bias**（bias 先加会被 AR 乘 world）；F32 CPU 对拍档强制两步 |

**踩坑（数值门抓到）**：cuBLASLt 的 A/B 操作数序必须与 `gemm_ex` 一致
（**A=权重、B=激活**）。反了不报错，会拿权重当激活算出同形状垃圾（首版
`max|merged|` 0.476 → 3.63 报警，`matmul_nt_bias_matches_bias_add_gpu`
Δ=3.5 抓到；修正后 Δ ≤ 3.9e-3）。

**收益**（塔 3520 patch，非剖析墙钟；`qwen4_tower_perf_gpu`）：

| 网格 | 融合前（plain/scoped） | 融合后 | 变化 |
|---|---|---|---|
| 3520 patch | 111.1 / 100.8 ms | **104.0 / 95.7 ms** | −6.4% / −5.1% |
| 64 patch | 58.4 / 69.4 ms | **45.6 / 54.9 ms** | −22% / −21% |

（大图已是 GPU 界 ⇒ 只省掉 bias 那 7 ms；小图是 host 界 ⇒ 省 111 发 ≈ 10 ms 更明显。）

**引擎端到端（`vlm.tower`，44×80 图，TP2 复制档）**：p50 **118.1 → 97.1 ms**
（−18%；相对最初的 165.5 ms 累计 −41%）。TP1（单 3090 paged，4×4 图）
p50 66.8 ms。正确性：TP2 颜色 **8/8**、空间 4/4、双图按序 ✓；TP1 8/8、空间 4/4。

### 7.5 已落地优化③：bias+GELU epilogue、残差加+LN 融合（2026-12-07）

**① bias+GELU（`cublas_gemm_f16_gelu_bias`，`EPILOGUE_GELU_BIAS`）**
- 塔 MLP fc1 从 `GEMM(bias) + gelu` 两发变 **一发**（−27 发）。
- ⚠️ cuBLASLt 的 GELU = **erf 精确式**；Qwen4 配置是 tanh 近似。两者差
  ≤3e-4（f16 舍入量级，27 层后仍远小于 5% rms 金标带）。**merger fc1 本来就是
  erf ⇒ 逐语义精确**（同走该 epilogue）。
- 门：`vision_fusions_match_two_step_gpu` 的 gelu 段 **Δ=3.9e-3 / ref=4.86**。

**② 残差加 + LayerNorm（`owl_add_layernorm_f16`，自写核，双输出）**
- 一次写 `sum`（新残差基）与 `ln`（LN 输出）：`sum` 先落 f16 再被 LN 读，
  与旧两步的舍入点逐位一致（实测 **sum Δ=0**、ln Δ=1.95e-3）。
- 声明技巧：`ln` = `Op::CallDst` 的 **dest**（节点值 ⇒ 消费者天然依赖）；
  `sum` = `t_inout` **侧输出块**（`Op::Uninit` 父块）。它的消费者（下一层
  fused add+LN）同时依赖 `ln` 的后继 ⇒ **结构化传递依赖**，不需要
  `join_after`（那条路要求真有支流，否则 `launch_join` 响亮拒）。
- 流水：预计算第 0 层 LN1；每层 `x+attn` 配 norm2、`x+mlp` 配下一层 norm1
  ⇒ 27 层共 53 发融合（末层残差退普通 add）。只接 F16（CPU f32 对拍走两步）。

**收益**（`qwen4_tower_perf_gpu`，非剖析墙钟；两次运行取中）：

| 网格 | 只有 bias-epilogue | **+gelu / add+LN** |
|---|---|---|
| 3520 patch | 95.7–96.3 ms | 96.3–98.9 ms（噪声内，GPU 界） |
| 1024 patch | 58.0 ms | **47.2–52.5 ms（−9~−19%）** |
| 64 patch | 54.9 ms | **44.0–49.8 ms（−9~−20%）** |

正确性：TP2 e2e 颜色 **8/8**、空间 4/4、双图按序；TP1（paged）同前。塔冒烟
`max|·|=0.4758`（与融合前一致到 f16 末位）。

### 7.6 按 grid 捕获 CUDA 图：已落地（缺省开；2026-12-07）

实现（`[vision] graph`，缺省 **true**；`engine/src/exec/phases.rs`
`capture_tower_graph`）：
- 只对**复制档塔**（`tp_world == 1`）与 ≤1024 patch 的网格；大图仍 eager；
- 首图 eager 求值同时 `meter_take()` 量"分配总和"；随后预分配 7 个输入叶
  （px + 6 张表，`Owner::System`/`AssetClass::Graph`）、htod 表、`graph_begin`
  → **plain 归约**（窗内零 free）→ `graph_end`；`slab hint = metered + 2MiB`，
  超过 256 MiB 拒捕（回落 eager）；
- 后续同 grid：`htod_batch(px 叶)` → `graph_launch` → 根块拷进"精确尺寸"
  缓存块；**图根块归图的 slab ⇒ 拷贝后不 free**（见下）；
- 捕获失败 ⇒ `graph_abort` + 该 grid 标记"不可捕获"，不重试。

**踩坑定谳（"幽灵归还"）**：首版在回放后把**图根块**（slab 内 carve 块，
不在账上）当普通求值根块 `free` 掉 ⇒
`free: 幽灵归还 —— 账上无 id=… 的在借登记`；而且它还会毁掉后续回放。
修法 = 回放分支带 `graph_root=true`，缓存拷贝后**跳过 free**（图内块由下一次
回放原地重写）。此前另一层修正也保留：叶/图块归 `System/Graph`（turn 收尾
不碰）、窗内**plain 归约**（carved 块不可归还，scoped 回收会打账本）。

**实测（e2e，`vlm.tower`）**：

| 档 | p50（同 grid 回放） | 首图（eager + 捕获） | 质量 |
|---|---|---|---|
| TP2 · FP8（4×4 图 ×8 张不同像素） | **0.5 ms**（eager 64.7 ms） | ~320–520 ms | 8/8 色、双图按序、空间 4/4 |
| TP1 · FP8 · paged K=64 | **0.5 ms** | ~360 ms | 8/8 色、空间 4/4 |

> 8 张不同像素走同一张图、颜色全对 ⇒ 回放正确（不是"只对首图"）。

### 7.7 还没做（按收益排序）

1. **大图（>1024 patch）的图档**：slab = plain 归约的分配总和（1024 patch 已近
   300 MiB）⇒ 需要"窗内锚定回收 + 账本侧不回滚 pinned free"才能把定尺压到峰值
   （≈ 30–60 MiB）。当前按 256 MiB 上限自动拒捕。
2. FI 非因果 hd=72 的 tile 调参（48→~60 TFLOPS 量级，外部库参数）。
3. 大图仍 GPU 界（GEMM 86% 峰值 + FI 48 TFLOPS），余量在算法不在融合。

## 8. 真图预处理与 HTTP 面（第三刀，2026-12-07 晚）

### 8.1 预处理契约改为「检查点产出」

`crates/models/src/vlm/preprocess.rs` 新增 `Spec`（patch/temporal/merge/
min_pixels/max_pixels/mean/std）与 `Spec::from_preprocessor_json`；`from_bytes_with`
/ `from_image_with` / `smart_resize_spec` / `patchify` 全部吃 `Spec`
（`mean/std` 从硬编码 0.5 改为逐通道仿射；0.5/0.5 时逐位同旧式，
**bird.png 像素指纹 `0xd44c4b2a274d0a91` 不变**）。

`loader.rs` 装塔时读 `preprocessor_config.json`：

- 缺失 ⇒ 拒启（图像预处理契约不可确定，不许猜）；
- 与 `config.json` 的 visual 几何（patch/temporal/merge）不一致 ⇒ 拒启；
- `unsupported_reason()` 非空（当前实现面 = Qwen2-VL 口径）⇒ 拒启；
- 通过则 `[boot] 图像预处理契约：patch=16 temporal=2 merge=2 …` 入日志。

Qwen4 两个检查点（FP8 / AWQ-INT4）的 config 与实现面逐字段相等。

### 8.2 翻档

三个 `profiles/qwen4-*.toml`：`[vision] enabled = true`、`graph = true`。
schema 要求两个键**显式在档**（此前缺 `vision.graph` / 非 paged 档缺
`store.moe.profile` ⇒ 拒启）：3090-tp2 补

```toml
[store.moe]
enabled = false      # 全驻留，不走 paged 槽
profile = ""         # schema 要求显式；全驻留时无意义
```

### 8.3 真图 → HTTP（`cli --workload vision-real`）

新增 suite（`apps/cli/src/workload/scenarios.rs`）：

| 场景 | 素材（真实内容） | 提问 | 答案 | prompt tok |
|---|---|---|---|---|
| `real_image_animal` | bird.png（**企鹅**） | what animal | `penguin` | 256 |
| `real_image_colour` | flower_blue.png（**粉色雏菊**） | dominant colour | `pink` | 367 |
| `real_image_order` | cat.png（牧羊犬）+ dog.png（幼猫） | 哪张是猫（1/2） | `2` | 343 |

`3/3 passed`；单轮 410–526ms（含 187/298 tok 图像 prefill）。
数据面 = OpenAI `image_url` + `data:image/png;base64,…`（http URL 仍拒，
本刀范围只做 data URL）；模板每图一个 `<|image_pad|>` 由服务面展开成
`grid_h*grid_w/4` 个；tokenizer 走 `tokenizer-compat/tokenizer.json`
（image_pad = 248056，已有协议金标门）。

**坑**：`[runtime] max_generation_length = 256` 时若开思考，256 tok 全花在
reasoning 上、`content` 为空 ⇒ 真图单问必须 `chat_template_kwargs =
{"enable_thinking": false}`（`ctx.thinking(false)`）。开启思考时会先输出
"The user is asking what animal…" 然后被长度截断。

### 8.4 agent 端到端（工具 + 图像回灌 + 多轮）

自写客户端（python stdlib，`/tmp/owl_agent_e2e.py`）驱动 8136：

- 工具：`look(A..D)`（返回**真图** data URL 的 tool 结果）、`write_note(text)`
  （写共享笔记文件）；
- system 教它工作流：先取图 → 再写笔记 → 最后复述；
- T1：A=企鹅照、B=粉花照，要求 `animal=<…>; colour=<…>`；
- T2（同会话续轮）：C=牧羊犬、D=幼猫，要求 `cat=<1|2>`。

实测（Qwen4-35B-A3B FP8 TP2，enable_thinking=false）：

| 轮 | 工具调用 | prompt tok | completion | 结果 |
|---|---|---|---|---|
| T1 r1 | `look(A)` + `look(B)`（同一回复两发） | 385 | 48 | finish=tool_calls |
| T1 r2 | `write_note("animal=penguin; colour=pink")` | 961 | 31 | tool_calls |
| T1 r3 | — | 1012 | 7 | `animal=penguin; colour=pink` |
| T2 r1 | `look(C)` + `look(D)` | 1084 | 48 | tool_calls |
| T2 r2 | `write_note("cat=2")` | 1439 | 27 | tool_calls |
| T2 r3 | — | 1485 | 3 | `cat=2` |

判据 9/9 PASS：先调 look 再作答（两轮）、两图都取用、`write_note` 被调用、
笔记内容与像素一致（penguin/pink、cat=2）、最终回复非空且一致。
⇒ 视觉 + 工具协议 + 多轮上下文 + 图像回灌全链在 HTTP 服务面上成立。

### 8.5 复跑

```bash
# 起服务（读模型 33 分片 + 塔，~33s 到 health）
setsid nohup ./target/release/server -p profiles/qwen4-35b-a3b-3090-tp2.toml \
  --log-level info --log-file /tmp/owl-qwen4-vision.log >/tmp/owl.out 2>&1 &

# 真图三连（OpenAI data URL）
./target/release/cli --workload vision-real --url http://127.0.0.1:8136

# agent 端到端（工具 + 图像回灌）
uv run --no-project --python 3.12 python /tmp/owl_agent_e2e.py
```

> 并发注意：该档 `[runtime] max_concurrency = 1`、KV 池 85 MiB（8192 tok），
> 多图长会话要按池定档；本刀两条门都远低于上限。

## 9. 用 Pi Agent 直接驱动（2026-12-07 晚，用户指派）

Pi Agent（`pi 1.7.0`，本机 `/home/div/.local/bin/pi`）可以直接当 owl 的客户端。
`~/.pi/agent/models.json` 新增 provider（已落盘，原文件备份在
`/tmp/models.json.bak.*`）：

```json
"owl_qwen4_3090": {
  "name": "owl · Qwen4-35B-A3B 双 3090 Ti TP2(8136)",
  "baseUrl": "http://127.0.0.1:8136/v1",
  "api": "openai-completions",
  "apiKey": "local-no-key",
  "compat": { "supportsDeveloperRole": false },
  "models": [{
    "id": "qwen4-35b-a3b", "reasoning": true, "input": ["text", "image"],
    "contextWindow": 8192, "maxTokens": 256,
    "thinkingLevelMap": {"off": "none"},
    "compat": {"maxTokensField": "max_tokens", "thinkingFormat": "qwen-chat-template",
               "supportsReasoningEffort": true}
  }]
}
```

跑法（非交互，工具只开 read/write/bash；`--thinking off` 必给，见 §8.3）：

```bash
pi --no-session -p --mode json --model owl_qwen4_3090/qwen4-35b-a3b \
   --thinking off --no-context-files --no-skills --no-extensions \
   --tools read,write,bash -- "<任务>"
```

### 9.1 任务一：读图 → 写文件 → 作答（单图）

`read assets/images/bird.png` → `write /tmp/pi_owl_answer.txt = "penguin"` →
回复 `penguin`。pi 的 `read` 把 PNG 作为 `image` 块塞进 tool result，
服务端日志 `images=1/tokens=187`、tower 34.6ms；第二轮同一图像命中引擎
逐图缓存（`新图=0 tower=0.0ms`）。

### 9.2 任务二/三：两图判别（文件名的坑 + 对照实验）

同一问题「哪张图里有猫」，两张素材实为 **牧羊犬**（`cat.png`）与
**幼猫**（`dog.png`）：

| 提示里给的名字 | 模型答案 | 判定 |
|---|---|---|
| `assets/images/cat.png` + `assets/images/dog.png` | `cat.png` | **错**（文件名 "cat" 诱导，不是视觉失败） |
| 复制成 `/tmp/e2e/img1.png`（牧羊犬）+ `img2.png`（幼猫） | `/tmp/e2e/img2.png` | **对** |

结论：**agent 评测素材必须用中性文件名**，否则模型会读文件名而不是像素
（本轮模型两次都完整 `read` 了两张图、`image` 块在场，`images=2/tokens=268`）。
这条也解释了为什么 CLI 的 `real_image_order` 判据不含文件名。

### 9.3 注意

- 该档 `max_generation_length = 256`，pi 的工具调用 JSON 足够，但长回答会被截断；
  要更长回答用 `--set runtime.max_generation_length=…` 起服务（同时按池定档）。
- 8192 上下文下 pi 的系统提示 + 工具表 + 图（187 tok/张）实测 1.1–1.6k tok，余量充足。
- `--no-context-files --no-skills --no-extensions` 只为把提示压到最小；
  正常用可去掉（注意上下文预算）。
