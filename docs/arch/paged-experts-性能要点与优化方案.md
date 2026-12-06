# Paged Experts 性能要点（Strata / SGLang 对照）与 owl 优化方案

> 2026-12-05。输入：`repos/Strata`（expert cache / expert source）、
> `repos/sglang-main`（`srt/layers/moe/paged_experts` + JIT 核）、本分支实测。
> 结论先行：**owl 的 paged 链路在 decode 上不是瓶颈（+0.15 ms/层），
> 真正的性能缺口在 prefill 多波搬页（+27~66 ms/层）**；搬页核带宽只有
> ~6 GB/s（PCIe 上限 ~20 GB/s），这是第一优化点。

---

## 1. SGLang 的实现要点（性能视角）

### 1.1 两条执行器（同一份驻留状态）

```text
EagerExecutor   主机决定驻留（counts.tolist() 一次同步），
                page_in = gpu[slot].copy_(host[expert], non_blocking=True)
                —— 走**拷贝引擎**（memcpy），任意波数
DeviceExecutor  GPU 决定（decide 核）+ gather 核（读 pinned host 的 UVA 指针）
                —— 无 host 同步，可被 CUDA graph 捕获；
                只服务「T·top_k ≤ K」的单波步（decode ≤ K/top_k 个请求）
```

**要点**：eager 用拷贝引擎（DMA），捕获态才用 SM 搬页核；两者共享
`LRUPolicy` / `DeviceResidency`，捕获与未捕获步之间驻留自然延续。
owl 只有后者（整模一张 DAG，无 host 断点），所以**搬页核的效率就是全部**。

### 1.2 decide 核（`paged_experts_decide_kernel`）

- 1 block × **256 线程**（实测 1 warp 14.88 µs → 8 warp 4.36 µs，16 无收益）；
- 把 `expert_slot[E] / slot_expert[K] / lastuse[K] / topk[T]` **staged 进
  dynamic shared**（依赖加载 → 块内并行）；
- 迁移列表用 **warp ballot compaction**；受害者搜索是 **warp 并行扫描 +
  shuffle 归约**（不是 thread-0 串行）；
- **同一发射里写 run_ids/run_w**（每条 entry 的 slot 与路由权重）——
  下游 runner 不需要单独的 slot_ids 核；
- `n == 0` 时**不写回两张表**（只写 lastuse）：400 个 coalesced store 省掉；
- 动态 smem 按 E+2K+2T 计算，>48 KiB 时切到设备最大值（auto-K 的层会更大）。

### 1.3 gather 核（`paged_experts_gather_kernel`）

- **一次发射搬一层所有 paged tensor**（hosts/gpus/row_bytes 三个指针表）；
- **扁平 grid-stride**：`for j in grid_tid()..n*row`，按行宽选 16B/4B/2B 向量；
- `blocks` 由调用方给：
  - decode 独占总线：`blocks` 取默认，实测 2048×512 的网格虽然更能打满链路，
    但端到端**慢 5%**（启动税）⇒ decode 少搬页时用**小网格**；
  - 与计算重叠（pre-copy）：`blocks ≤ 32`（半 SM 上限），实测重叠度
    0.88~0.95、只吃 1.6% 带宽；256 blocks 会把层拖慢 1.7~2×。
- 与我们的差别：我们的 copy 核是 **grid=(E,6)、每 (expert,segment) 一个
  256 线程 block**，每 block 512 KiB 顺序循环 —— 单块内 MLP 低、块数虽多但
  被 segment/expert 维切碎；实测只有 ~6 GB/s（见 §3）。

### 1.4 pre-copy（把下一页移出关键路径）

- 侧流；用**下一层的 router（一次 GEMV）**作用于**本层输入**预测下一层专家；
- `margin=0`、`MAX_COPIES=3`、`blocks=min(32, SM/2)`；
- 预测对 ⇒ 下一次 decide 看到的是命中；错 ⇒ 白搬 + 占一个 LRU 槽；
- 只在「plain softmax top-k」路由的层对之间安装；prefill 的 breakable 图
  会把 fork/join 拆开 ⇒ 不装。

### 1.5 其它

- `sizing.py`：K 在权重装载后、KV 分配后由预算决定（auto），并打印 K 与依据；
- prefill 用 **breakable graph**（paged 层是 eager break），decode 用整图；
- 捕获 decode 的 batch 上限 = `K // top_k`；
- disk tier：O_DIRECT、4 KiB 对齐对象、4 读者/6 读工、暂存文件原子发布。

---

## 2. Strata 的实现要点（性能视角）

### 2.1 为什么必须上 VRAM（立项数据）

- 单 token 专家字节 **663.6 MB**，40 GB/s ⇒ **16.2 ms**；token 总时长 ~53 ms；
- 残差链严格串行 ⇒ CPU 专家池的 19 ms 只有 **1.055 ms 被隐藏**（96% 暴露）；
- ⇒ 唯一出路是把专家放进 VRAM，只留给 GPU 放不下的部分走 CPU/文件。

### 2.2 槽位与驻留表

- `ExpertCache`：`n_slots × blob_bytes` 设备段 + `[n_layers, n_expert]`
  驻留表；**分配后回读实际显存**（不信规划器）；
- **per-layer admission**（`set_per_layer_admission`）：层 l 只能用
  `[l*q, (l+1)*q)` 的槽。全局先来先占会**把整个缓存交给前 26 层的 position-0**
  （实测命中率 2.97% vs 潜在 21.4%）。

### 2.3 驻留策略：profile + 在线热度

- `profile.bin`（STRP 格式）按**全轨迹路由频率**排序 (layer, expert)；
  `h_expert` 十折留一实测 **0.6447**（强制 miss 策略只有 0.4864）；
- `rank_learned_profile` 把「当前驻留 + 在线 heat + 原 profile」合成新排名，
  `--expert-profile-save` 落盘 —— 下次启动直接从这个排序开始；
- **adaptive tier** 在轮次间用 staged exchange 换页：
  `stage_exchange`（拷到临时缓冲）→ `commit_exchanges`（拷贝落地后改账），
  计算与换页重叠（"both compute until the swap lands"）。

### 2.4 CS-T：路由感知预取（文件层）

- CPU 池开始第 l 层时，后台线程用**第 l+1 层 router** 作用于第 l 层 MoE
  输入（`bf16_rows_dot_multi`，≤8 token），取 top-k，去掉已在 GPU/RAM 的，
  `madvise(MADV_WILLNEED)` / `PrefetchVirtualMemory` 预热文件页；
- 实测 **+14%**（6.9 → 7.9 tok/s），一半 SSD 读被预测中；
- 只预热、不改语义。

### 2.5 其它

- pinned + `cudaHostRegister` 的 arena；`device_alias` 让 GPU 直接走 PCIe
  读（`pcie_frac` 控制 CPU 计算 vs PCIe 拷贝的分流，平衡两侧带宽）；
- `fill_many` / `prefetch` / `prefetch_pairs`：批量取，避免逐 expert 的
  系统调用与页缓存抖动；
- `begin_layer(layer, ids, k)` 钩子在首 expert 之前启动读盘，与量化重叠。

---

## 2.6 **本机 PCIe 事实**（决定搬页上限）

```text
nvidia-smi: pcie.link.gen.max = 3（Gen3），width 因卡而异：
  01:00 (3080)  x8   → 拷贝引擎 H2D 实测 6.50 GB/s
  C1:00 (3080)  x16  → 13.07 GB/s
  41:00 (3090)  x8   → 6.50 GB/s
  42:00 (3090)  x16  → 13.08 GB/s
  81:00 (4080)  x16  → 13.09 GB/s
```

⇒ **TP2 两个 rank 的搬页带宽不对称（x8 vs x16，2×）**：prefill 每 chunk
的搬页时长由 **x8 那张卡**决定。owl 的 copy 核实测 ~6 GB/s ≈ x8 链路的
~92% ⇒ **核本身已贴着链路极限，P0「搬页核带宽」不是软件问题**。
（早期把 6 GB/s 归因为核效率是错的；对照 torch `copy_` 的拷贝引擎同卡片
也是 6.5 GB/s。）

可选的硬件级动作：把两张 3080/3090 都插到 x16 槽（或换 bifurcation），
prefill 搬页直接 ×2；软件侧则只能靠 **重叠**（P4）与 **少搬**（P2/P3）。

## 3. owl 当前实测（2×3080 20G / 官方 FP8 / 单层真实权重 / release）

微基准：`OWL_TEST_DEVICE=<BDF> OWL_PAGED_BENCH=<N> OWL_PAGED_BENCH_T=<T>
OWL_QWEN4_PAGED=64 OWL_QWEN4_FP8=<ckpt> cargo test --release -p owl-models
--lib 'moe::paged::gpu_tests::real' --features owl-kernels/device,...`

| T | 形态 | full（ms/层） | paged（ms/层） | 差 | 说明 |
|---:|---|---:|---:|---:|---|
| 1 | 单波 | 1.38 | 1.52 | **+0.15** | 无搬页；纯 4 个额外节点（host 侧 ~37 µs/节点） |
| 1 | 单波，冷路由 | 1.44 | 1.64 | +0.20 | 少量 miss 拷贝被后续核覆盖 |
| 8 | 单波（64 条目 = K） | 1.53 | 1.63 | +0.10 | 同上 |
| 16 | 4 波 | 1.84 | 28.7 | **+26.9** | 搬 ~100 expert（150 MB）⇒ ~6 GB/s（x8 链路极限） |
| 512 | 4 波 | 2.75 | 66 | **+63** | 搬 256 expert（384 MB）⇒ ~6 GB/s |
| 2048 | 4 波 | 7.8 | 63 | **+55** | 同上（拷贝是常数，按 chunk 摊薄） |

结论：

0. **copy 核已贴链路极限**（见 §2.6）：150 MB / 26 ms = 5.8 GB/s ≈ Gen3 x8 的
   拷贝引擎（6.5 GB/s）。→ 优化方向不是"把核写快"，而是 **少搬 + 重叠**。
1. **decode（T·top_k ≤ K，单波）paged 税 ~0.1 ms/层**（P1 后），40 层 ≈ 4 ms/token；
   而 Qwen4 eager 基线 ≈ 0.9 s/token ⇒ **paged 占 ~0.6%**，优化它今天不改端到端。
2. **prefill 多波**每层要搬「本 chunk 路由到的所有 expert」，实测
   **~6 GB/s**（PCIe 上限 ~20 GB/s）⇒ 每层 27~66 ms；chunk=2048 时
   单 rank 约 0.6~1.0 s/chunk，**TTFT 的主要成本**。
3. 单波额外开销（+0.15 ms/层）主要来自**解释器逐节点 host 成本**
   （~37 µs/节点），不是 GPU：→ 节点数、图捕获是 decode 的两个杠杆。

---

## 3.1 prefill 的数学（决定一切）

```text
每 chunk 必须把「路由到的 expert」搬一遍；一个覆盖全部专家的 chunk
≈ 1.5 MiB/rank/expert × 256 expert × 40 层 = 15.0 GiB/rank（FP8, TP2）
x8 卡（6.5 GB/s）⇒ 2.4 s/chunk；x16 卡（13 GB/s）⇒ 1.2 s/chunk
⇒ prefill 吞吐 ≈ chunk_tokens / 2.4 s：
   chunk 2048 → ~850 tok/s；chunk 8192 → ~3400 tok/s（拷贝被摊薄）
⇒ 对 paged 档，**chunk 大小是第一旋钮**（受激活/KV 显存限制，2048~4096）。
```

推论：

1. 用 **INT4/W4A8**（AWQ 产物已有）⇒ 字节减半 ⇒ chunk 时间减半；
2. 用 **x16 槽**（硬件）⇒ 再减半；
3. 叠加两者：15 GiB → 3.75 GiB ⇒ chunk 2048 约 0.6 s（x8 3.75/6.5）。
4. 重叠（双缓冲）收益有限：每波 copy ~C、GEMM ~G 且 C ≫ G（C≈15ms, G≈2ms
   每波 @chunk 2048）⇒ 完美重叠最多省 ~13%。**先做"少搬"，不是"重叠"**。
5. 全驻留放得下时（2×3090 的 FP8 档）paged 没有意义 —— 那是容量档，不是速度档。

## 4. 优化清单（按收益/风险排序）

### P0 搬页核带宽 —— **已定谳：不是软件瓶颈**（2026-12-05 晚）

- 实测 copy 核 5.8 GB/s；同卡 `torch.copy_`（拷贝引擎）6.5 GB/s、
  链路 Gen3 x8 ⇒ **核已用掉 92% 链路**。行内 4 段 + 4 深 `__ldg` 展开
  （本次已实现）没有收益（28.7 → 28.3 ms，噪声内）。
- 真正的动作：**x16 槽位**（硬件，×2）或 **P4 重叠**（软件）。

### P1 单波节点收缩（decode）—— **已实现并实测**

- **单波去掉 `unpermute` + `merged`**，直接 `combine(ye, disp)`（同一加法序
  ⇒ 与全驻留逐位一致，层门/真权重门全绿）；
- **`slot_ids` 单波收口 `offsets`**：一个 1024 线程 block 同时写
  `ids_r/out_w/off[K+1]`（n ≤ K ≤ 1024），省掉 `offsets` 节点；
- 单波 12 → 10 节点；实测 T=1：**+147 → +99 µs/层**（40 层 ≈ 4.0 ms/token，
  原 5.9 ms）。T=16 多波不变（P4 的领域）。

### P2 预取 / pre-copy（命中率与延迟）

- **下一层 router 预测**（Strata CS-T / sglang pre-copy）：在层 L 的 MLP 输入
  上算 L+1 的 router logits（一次 GEMV），把 Top-≤3 的缺失专家提前搬进
  L+1 的 LRU 空槽；side stream 不可用时至少把拷贝提前一个节点。
- 收益取决于命中率与搬页延迟占比；decode 单波 miss 少时收益小，
  **K 小 / 长上下文 / 大 batch** 时明显。

### P3 驻留策略升级（同 K 更高的 h）

- **profile 排名**：把在线 heat + 落盘 profile 引入 plan 核的驱逐键
  （现在只有 LRU）。Strata 的实测差距 0.4864 → 0.6447。
- 初始化：从「0..K-1」改为**热专家集**（一次 profile 生成，JSON/二进制）。
- **per-layer 槽配额**（Strata 的教训）：全局 LRU 在真实路由下会偏；按层
  固定配额 + 层内 LRU 更稳。

### P4 prefill 搬页与计算重叠（TTFT 的大头）

- **双缓冲槽 bank**：wave w 从 bank A 计算时，wave w+1 搬进 bank B；
  K 取一半即可保持同显存（K=32 × 2 bank = K=64 的显存），
  预期隐藏 50~75% 的搬页时间。
- wave 0 先放 resident（已实现）；跨 chunk 只有最后一波的 K 个 resident。
- chunk 越大摊薄越好（profile 已 2048）。

### P5 图捕获（decode 的终极解）

- 我们的 6 个 paged 核都无 host 工作、无动态 grid ⇒ 可捕获；
- 需要引擎的图槽位声明（block 形状固定；`zeros` 在捕获外预分配）；
- 收掉 ~37 µs/节点 × ~12 节点 × 40 层 ≈ **18 ms/token** 的 host 成本。

### P6 K 自动定档

- 按 boot 预算（KV 之后剩余）自动求 K，打印依据（sglang sizing 同款）；
- 现为 profile 必填，易配错（K 过大挤压 KV，过小命中率崩）。

---

## 5. 进度与下一刀

- ✅ **P1 单波节点收缩**：已实现（`slot_ids` 收口 offsets；单波直接 combine），
  T=1 +147 → +99 µs/层，逐位门全绿。
- ✅ **P0 定谳**：copy 核贴链路（Gen3 x8 的 92%），不再投入软件优化。
- ⏭ **P4 prefill 少搬**（当前最大缺口）：按 §3.1 —— ① chunk 取大
  （2048~4096，profile 已调）；② W4A8 INT4（字节减半，AWQ 产物就绪）；
  ③ x16 槽（硬件）；双缓冲重叠收益 ≤13%，降级。
- ⏭ **P2 预取/ pre-copy**（下一层 router 预测 + 提前搬 ≤3 个）。
- ⏭ **P3 profile 驻留**（同 K 提升 h）+ 命中率插桩（全局 stats，步末一次 dtoh）。
- ⏭ **P5 图捕获**（收 ~37 µs/节点 × 10 节点 × 40 层 ≈ 15 ms/token 的 host 成本）
  与 **P6 auto-K**。

---

## 6. Strata 同机同模型实测（2026-12-05 深夜，基线）

引擎：上游 `main` @ `067c61cde`（0.1.74），**从源码构建** `-DSTRATA_ENABLE_CUDA=ON
-DSTRATA_GEOMETRY=q4_lite -DCMAKE_CUDA_ARCHITECTURES=86`（q4_lite = Qwen4-35B-A3B 的
编译期几何；上游 0.2.26 已支持本模型）。模型：我们本地 **unsloth UD-IQ4_XS**
（32GB GGUF；`qwen4_split_gguf.py` 造 trunk40 + `iq_pack.py` 造 native pack，
PLE 表用 shard2 的 `per_layer_token_embd`）。卡：**单 3080 20G @01:00（x8）**，
与 owl 侧同一张卡；owl 是 TP2（两卡）。

```text
expert arena: 16.25 GiB pinned RAM（2.42 GiB/s 载入）
expert cache auto: 16.39 GiB free → 9430 slots（无 profile）
                    + profile（40×256 全量排名）→ 9737 slots = 15.45 GiB VRAM
PCIe probe: 6.5 GB/s → pcie_frac 0.18（与我们同口径）
CPU share: 冷 cache 时 90% 的 expert 在 CPU 上算；95% 驻留时降到 5%
```

| 场景 | 数值 |
|---|---|
| **prefill 2118 tok，冷（无 profile，5 chunk×512）** | 1657 ms = **1278 tok/s**（DMA 3782 blobs；CPU 8319） |
| **prefill 2118 tok，95% 驻留（2 chunk×2048）** | 666 ms = **3180 tok/s**；TTFT 1004 ms（DMA 501 blobs ≈0.9 GB；CPU 60） |
| **decode 32 tok，95% 驻留** | 219 ms = **146 tok/s**（cache hit 98.1%） |
| decode 32 tok，短 prompt | 168 ms = **191 tok/s** |

对照 owl paged（2×3080，FP8，K=64，chunk 2048）：

| | owl paged | Strata（同卡同模型） |
|---|---:|---:|
| prefill | ≈**760 tok/s**（2.5 s/chunk，全搬 15 GiB/rank） | **1278–3180 tok/s** |
| expert 驻留 | 2560/10240 = **25%**（3.75 GiB/rank） | **9737/10240 = 95%**（15.45 GiB） |
| miss 处理 | **PCIe 拷贝**（6.5 GB/s） | **CPU 计算**（RAM，22 workers）+ 少量 DMA |
| decode | ≈1.1 tok/s（Qwen4 eager 基线，非引擎优化档） | 146–191 tok/s（token graph / Q4-OPT） |

结论：

1. 2.4 s/chunk 是 **25% 命中率 + 只走 PCIe** 的价格；Strata 在 **95% 命中**下
   同一段拷贝只剩 **132–140 ms/chunk**（0.9 GB / 6.5 GB/s），prefill 的 80% 是计算。
2. 命中率的分水岭是 **槽位显存**：Strata 把 **15.45 GiB 全给 expert cache**（dense
   native 只用 ~1.5 GiB + 333 MiB host-mapped embedding），owl 的 K=64 只有
   3.75 GiB/rank。
3. 对 owl 最直接的一刀 = **W4A8（AWQ-INT4）**：expert 字节减半 ⇒ 单 rank 全部
   256 expert ≈ 7.5 GiB，20G 卡可 **K=256 全驻留**（prefill 不再搬页）；
   再叠加 **CPU 专家计算** 才追得上 Strata 的冷 cache 档。

## 7. AWQ-INT4 实测补记（2026-12-05，K=256 全驻留）

```text
2×3080 20G / TP2 / AWQ g32 / K=256（9.1 GiB/rank）/ release / ctx 8192
prefill: 512 → 1015 tok/s | 1024 → 985 | 2048 → 794 | 4096 → 616
decode (32 tok): 7.2–10.6 tok/s
MoE 单层: T=1 2.5 ms | T=512 4.9 ms | T=1024 6.4 ms（×40 层；router 快核后）
router matmul: T=1024 2.82→0.19 ms（tiled 快核，逐位一致）
单 gate 节点墙钟 T=1 0.41 ms（纯 elementwise 节点 0.065 ms）
W4A16 GEMV 落地：与 GEMM 对拍 9.8e-4；T=1 层时 **不变**（2.57 ms）
```

结论修正：

1. **all-resident 并没有把 prefill 拉到 Strata 档**：MoE 只占 20%，
   attention/GDN/shared + eager 节点税是 80%。FP8 paged 时代的
   "2.5 s/chunk" 里搬页确实是主项，但去掉后露出的是引擎执行面。
2. **decode 的主项是每层 ~20 个节点的 eager 税**（GEMV 换上后层时不变，
   单节点 0.065 ms，gate 节点 0.41 ms）；下一步 = **token graph**，
   不是继续换 GEMM/GEMV 形态。
3. Strata 的 3180 tok/s 仍不可比：它带 token graph + 95% 驻留的 CPU 分算，
   而 owl 这档是 eager、纯 GPU、全驻留。W4A8 的价值已兑现为**显存**
   （9.1 vs 14.6 GiB/rank），prefill 收益被非 MoE 面吃掉。

