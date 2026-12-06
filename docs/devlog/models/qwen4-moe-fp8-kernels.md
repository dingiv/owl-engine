# Qwen4 MoE：FP8 块缩放 GEMM/GEMV + router + dispatch/combine（2026-12-04 深夜）

> 工作树 `packages/owl-worktrees/qwen4-35b-a3b`（分支 `feat/qwen4-35b-a3b`，未 commit）。
> 本文记录 Qwen4 routed expert 的**数值核**与 **route → dispatch → combine**
> 数据流：设计裁决、验收门、实测数字、踩到的坑。上游卷宗见
> [`../../arch/qwen4-35b-a3b-core-design.md`](../../arch/qwen4-35b-a3b-core-design.md)。

---

## 0. 一句话结论

Qwen4 expert 的 block-FP8（128×128 `weight_scale_inv`）在 sm86 上**可以不去量化成
f16 副本**直接算：`e4m3 → f16/f32` 在 MMA fragment / GEMV 累加处完成，
prefill 23.8 TFLOPS（同形状 int8 基线的 ~55%），decode（m=1）8.1 µs/2 MB。
router 的 top-8 与 CPU 参考 **ids 逐个相同**、同值按键序稳定；dispatch 的铺平序
与 CPU stable counting sort **逐位一致**，combine 固定 slot 序（无 atomic）。

---

## 1. 交付物

| 文件 | 内容 |
|---|---|
| `crates/kernels/cu/elems/gemm_f8w_a16_tc.cu` | `owl_gemm_f8w_a16_tc_mt_{f16,bf16}`：BM=64 / BN=128 / BK=64，双缓冲 cp.async |
| `crates/kernels/cu/elems/gemv_f8w_f16.cu` | `owl_gemv_f8w_f16`：decode 形态，一 warp 一行 + K 分片 |
| `crates/kernels/cu/elems/moe_router.cu` | `owl_moe_router_f32`：softmax → stable top-k → renorm |
| `crates/kernels/cu/elems/moe_dispatch.cu` | `owl_moe_offsets_f32` / `owl_moe_dispatch_f32` / `owl_moe_combine_f32` |
| `crates/kernels/src/ops/elems.rs` | 5 张新算子声明（自动进总表，392 张） |
| `crates/kernels/src/driver.rs` | 5 条拾取臂 + `gemv_f8w_qsplit` 单源 |
| `crates/models/src/qwen4/expert_gemm.rs` | `expert_gemm()`：块网格校验 + GEMM/GEMV 分流 |
| `crates/models/src/layers/moe.rs` | `route()` / `offsets()` / `dispatch()` / `combine()` + `DispatchLayout` |
| 测试 | `gemm_f8w_a16_tc_mt.rs`（4）、`moe_router_probe.rs`（2）、`moe_dispatch_probe.rs`（1）、`gemm_f8w_a16_tc_mt_bench.rs` |

---

## 2. 关键设计裁决

### 2.1 块缩放的落点：B 侧寄存器 / 每 tile 一个标量

`weight_scale_inv` 是 **128×128 一格**。选 BK=64（整除 128）且 BN=128（= scale
行块），于是**一个 k-tile 的整个 B tile 共享一个标量**。核里把这个标量乘在
`e4m3 → half` 转换之后（每个 MMA pair 一次 `__hmul2`），A 侧保持纯净。
不摊成 per-row `sw[rows]` —— 那会静默改语义（`gemm_i8w_*` 是 per-row）。

### 2.2 e4m3 → half 必须自己写

sm86 **没有** `cvt.rn.f16.e4m3x2`（sm89 起）。手写位运算：

```text
normal   : half = sign | ((e+8)<<10) | (m<<7)          # bias 7 → 15
subnormal: m × 2^-9（半精度里全规格），查 8 项表
NaN      : 0x7F/0xFF → half NaN（**不静默变成 480**）
```

### 2.3 二进制两条形态：MT GEMM（prefill）与 GEMV（decode）

MT GEMM 的 grid 是 `(rows/128, tokens/64)`：tokens=1 时只有 `rows/128` 个 CTA
（[1024,2048] 只有 8 个 SM），实测 **127 µs ≈ 16 GB/s**。decode 必须换成
带宽形态（一 warp 一行 + K 分片）。分流阈值 = **tokens == 1**
（GEMV 的 grid.y 是 token，即每个 token 各读一遍权重，多 token 必须回 MT）。

### 2.4 router 的稳定性键

`(float_bits(p) << 32) | ~idx` 的 u64 最大值：exp 后概率非负 ⇒ 位序 = 数值序；
同值取**小索引**（与 `torch.topk` 对拍口径）。块内归约是固定树 ⇒ 确定性。
**掩码不能写 -inf**：负数的位模式按无符号比较反而最大，会把已选项再选一次
（第一版踩到，改用 `chosen[]` 标志）。

### 2.5 dispatch 的确定性

块级 stream compaction：chunk 按槽号升序、warp 内 `__popc(mask & lanemask_lt)`、
warp 间按 warp 号升序 ⇒ 与线程调度无关。输出单缓冲 `[3n]`：
`token | weight | pos_of_slot`。combine 按 **slot 0..K-1** 固定序累加，
**不用 atomicAdd**（f32 原子加的求和序不确定）。

---

## 3. 验收门（全绿）

```bash
# FP8 GEMM/GEMV（4 门：CPU 参考 / M 分块逐位 / 越界不写 / GEMV 参考）
OWL_TEST_DEVICE=41:00.0 GDN_TRITON_BUILD=0 cargo test -p owl-kernels --features device \
  --test gemm_f8w_a16_tc_mt -- --test-threads=1 --nocapture
# router（2 门：参考对齐 / 同值小索引）
... --test moe_router_probe
# dispatch+combine（1 门：铺平序/反查表/固定序 combine）
... --test moe_dispatch_probe
```

实测（2026-12-04，3090 Ti 单卡）：

```text
[f8w] tok=37 rows=256 cols=512: max|ref|=3.74 max|Δ|=1.13e-3 rel=3.02e-4
[f8w-gemv] tok=1 rel=2.56e-4 / tok=3 rel=2.12e-4
[f8w] tok64 vs 2×tok32: 不等 lo=0 hi=0
[router] norm=true ids 全等 max|Δw|=1.49e-8；norm=false 1.12e-8
[router] tie ids = [3,5,...]（3 与 5 同值，3 在前）
[dispatch] n=20 E=8 铺平序/反查表与 CPU 逐位一致
[combine] max|Δ|=1.19e-7
```

### 3.1 单算子台（`gemm_f8w_a16_tc_mt_bench`，release）

`[1024×2048]`（gate|up，单 expert）与 `[2048×512]`（down）：

| m | FP8 GEMM | int8 MT GEMM | 比 | FP8 GEMV |
|---:|---:|---:|---:|---:|
| 1 | 127.5 µs | —（核要求 m≥2） | — | **8.1 µs / 260 GB/s** |
| 8 | 127.6 µs | 37.0 µs | 3.45× | 38.9 µs |
| 16 | 127.8 µs | 37.2 µs | 3.44× | 75.4 µs |
| 64 | 152.8 µs | 64.0 µs | 2.39× | 291 µs |
| 512 | 153.6 µs | 65.0 µs | 2.36× | 2.41 ms |
| 2048 | 362 µs（**23.7 TFLOPS**） | 199 µs（43.1） | 1.82× | 9.6 ms |

`[2048×512]` m=1：GEMV **5.4 µs / 194 GB/s**；m=2048 GEMM 23.3 TFLOPS。
`[8192×2048]` m=1：GEMV 41.4 µs / 406 GB/s（大形状才逼近带宽）。

**decode 预算**（8 experts × (gate|up + down) × 40 层）≈ **4.3 ms/token**，
距离纯权重带宽界（≈1.07 ms）还有 ~4× —— 见 §5。

---

## 4. 踩到的坑

1. **`sc.o` 与 `sc.a` 是同一块 shared（union）**：尾码写 out 前必须
   `__syncthreads()`，否则别的 warp 还在读 A fragment —— 实测 64/32 分块对拍
   出现 **1 元素 1 ULP** 漂移。`gemm_i8w_a16_tc_mt` 有同结构，已同修。
2. **e4m3 的 subnormal 不能省**：`e==0` 的值在半精度里全是规格数，
   用 `ldexpf` 直接算对但慢（GEMV 177 GB/s）；纯位运算 + 8 项表才快。
3. **GEMV 的 shared x 要 swizzle**（每 32 half 一个 pad）：lane 的 chunk 从
   `16·lane` 起，不 pad 时 32 lane 只落在 4 个 bank。
4. **K 分片数必须按 cols 选**：一律 4 切时 `cols=512` 每片只有 128 元素，
   32 lane 里只有 8 个有活，[2048×512] 从 5.3 µs 退化到 9.8 µs。
   单源 = `driver::elems::gemv_f8w_qsplit(cols) = min(4, cols/512)`。
5. **LUT 比位运算快**：e4m3 → float 每元素位运算 ~6 条指令；shared 256 项
   LUT 是 1 次 LDS（[1024,2048] m=1：211 → 279 GB/s）。
6. **router 的 -inf 掩码**（见 §2.4）。
7. **测试发射参数顺序**：GEMM 与 GEMV 的 `nkb` 位置相同，脚本替换时容易
   把 `qsplit` 塞进 GEMM 的 arg 列表（y 指针错位 = ILLEGAL_ADDRESS）。

---

## 5. 已知性能缺口 / 下一步

1. **decode GEMV 仍只有带宽的 ~1/4**（[1024,2048] m=1：260 GB/s vs 936 GB/s 峰值）。
   已排除：e4m3 转换（LUT 化）、bank conflict（swizzle）、并行度（K 分片/CTA 数）。
   余下怀疑：每 CTA 只有 4 warp 且每 warp 只跑 4 个 chunk（在飞请求仍偏少）、
   以及 2 MB 的核本身处在 launch/tail 时长的量级。下一步试
   （a）`qsplit=8` 或 2 行/CTA × 8 warp；（b）把 LUT 换成 `__constant__` 表；
   （c）把 x 走 L1（不落 shared）。
2. **grouped GEMM**：当前设计是"host 循环每个非空 expert 发一次 GEMM"，
   每次要等 `off[]` 回读（每层一次 D2H，~10-20 µs × 40 层）。生产版应做
   device-side 持久 grouped kernel（按 `off[]` 在核内循环 group），
   或把 host 回读换成 CUDA graph 外的预算表。
3. **ExpertBank 布局**：checkpoint 是每 expert 一个张量；需要 loader 拼成
   `gate|up`（`[E, 2·inter, hidden]`）与 `down`（`[E, hidden, inter]`）两块
   连续 FP8 bank + `[E, out/128, in/128]` scale bank，`narrow` 行切片即可
   喂现成核。
4. **Shared expert**：`shared_gate: Linear(H,1)` + `sigmoid` 门控的独立 MLP，
   与 routed 结果相加；这一步只需要现有 f16 GEMM。
5. **`SparseMoe::forward` 仍未接线**（`wired() == false`，毒化不变）——
   等 ExpertBank 到位后一次接：route → offsets → dispatch → gather(x) →
   逐 expert GEMM/GEMV → act → combine → + shared。

---

## 6. 第二轮（同日深夜）：bank 版核 + 整层端到端

### 6.1 新增/改动

| 文件 | 内容 |
|---|---|
| `cu/elems/gemm_f8w_a16_tc.cu` | 抽出 `owl_f8w_tile_body`（`m_base/m_count/block_n` 参数化）+ **`owl_moe_expert_gemm_f8w_f16`**（`grid.y = expert`，token 段由 `off[]` 在设备上取，块内按 BM 循环） |
| `cu/elems/gemv_f8w_f16.cu` | 抽出 `owl_f8g_lane_acc` / `owl_f8g_stage` + **`owl_moe_expert_gemv_f8w_f16`**（`blockIdx.y` = dispatch 行，expert 由 `off[]` 二分） |
| `cu/elems/moe_router.cu` | 输出改 **平面 `[2, T·K]`**（权重区 ‖ 下标区） |
| `cu/elems/moe_dispatch.cu` | 新增 **`owl_moe_combine_f16`**（生产臂；累加仍 f32） |
| `ops/elems.rs` / `driver.rs` | 3 张新声明 + 3 条拾取臂 |
| `models/qwen4/expert_gemm.rs` | `moe_expert_gemm` / `moe_expert_gemv`（bank 形状校验） |
| `models/layers/moe.rs` | `routed_forward` 改吃平面 router 输出 |
| 测试 | `moe_expert_gemm_probe`（2 入口对同一 CPU 参考）、`moe_layer_probe`（**整层**） |

### 6.2 为什么 grouped 核要「grid.y = expert」而不是 host 循环

模型层是**纯图构建**：`forward` 里没有 D2H 回读，也就没有 "读到每 expert 的
token 数再发对应数量的 GEMM" 这条路。E 是静态的 ⇒ 直接 `grid.y = E`，空
expert 的 block 读一次 `off[]` 就退出（decode 时 256 个 block 里 ≤8 个有活）。
负载不均由块内 m 循环吸收，正确性不依赖分布。

### 6.3 两个真 bug（这轮抓到的）

1. **router 输出布局**：`[T, 2K]`（行内交错）看着自然，但 `offsets` /
   `dispatch` / gather 全要**连续**数组 ⇒ 改成平面 `[2, T·K]`。
   交错布局要多一趟 compact 核，或者给三个核各加两个 stride 参数。
2. **combine 的 dtype**：`owl_moe_combine_f32` 只吃 f32，而 expert GEMM 输出
   f16 —— 直连会按 f32 解释 f16 位模式（实测整层相对误差 8.4e3）。补了
   `owl_moe_combine_f16`（累加 f32、读写 f16）。

### 6.4 验收

```text
[moe_expert_gemm] n=81 E=6 rows=256 cols=512 counts=[0,1,70,5,2,3] rel=6.07e-4
[moe_expert_gemv] 同上（decode 形态，expert 二分）              rel=3.09e-4
[moe-layer] T=4 K=2 E=8 H=256 I=128:
            route → dispatch → gather → gate/up GEMM → silu·mul → down GEMM → combine
            max|ref|=7.64  max|Δ|=9.77e-3  rel=1.28e-3
```

`moe_layer_probe` 是设计文档 §8 的「MoE 门」：**六个环节串起来**仍与 CPU
参考一致（含两次 f16 落盘的舍入）。分布刻意做坏：空 expert、1-token expert、
70-token expert（> BM=64，触发块内 m 循环）、scale 按
`(expert, r-block, k-block)` 三者都不同。

### 6.5 `SparseMoe` 现状

`crates/models/src/layers/moe.rs` 的前向链路（router F32 → route → offsets →
dispatch → gather → gate/up/down → silu·mul → combine → shared expert 门控）
已按上面这些算子接好；`wired() == true`，几何门是
`hidden % 128 == 0 && intermediate % 128 == 0`（`supports_fp8_bank`）。

**bank 拼装已落地（2026-12-04 晚）**：

```text
crates/models/src/formats/qwen4_bank.rs   Qwen4BankSource<S>
```

它把虚拟键

```text
...layers.L.mlp.experts.{gate,up,down}_proj[.weight_scale_inv]
```

按元素区间映射回

```text
...layers.L.mlp.experts.{e}.{proj}[.weight_scale_inv]
```

`native_dtype` / `copy_native_into` 走**原始 F8 字节通道**，不做
“解成 f32 再量化回去”；`take_range` 的每个子键错误都 `?` 上抛，不吞错。

`SafeTensorsSource` 同时补了：

- `F8_E4M3` 白名单 / 1B 元素宽 / 原生直拷；
- `open_dir_allow_metadata`：Qwen4 的 I64/I32/BOOL 元数据（PLE ngram
  vocab sizes/offsets）跳过，不误拒整目录；被 Want 索取则仍以缺键响亮失败；
- BF16 源 → F32 目标（router/shared_gate 的 F32 语义槽）。

真机门（官方 60GB checkpoint）：

```text
[qwen4-bank] loaded 4194304 bytes, first expert byte-identical
[qwen4-bank] router F32 + scale bank 通过
```

即 4 个 expert 的 gate bank（F8）逐字节等于源 expert0…3，router 的
BF16→F32 精确，scale bank 逐字节一致。模型级 `gpu_routed_forward` 与
kernel 级 `moe_layer_probe` 覆盖同一数值链路。

**loader 入口已接（同日）**：

```text
crates/models/src/formats/qwen4_load.rs
  Qwen4BankGeom::from_cfg
  open_qwen4_source(dir, cfg)          # SafeTensorsSource + Qwen4BankSource
  load_qwen4_dir(dir, face, ctx)       # Qwen4Model::new + eval_load
```

真机布局门（纯 host，不需要 GPU）：

```text
[qwen4-load] 1125 wants / 240 banks 全部命中
```

即官方 40 层的每一个 Want（含 240 个 expert bank、每 bank 256 个
per-expert 子键）都能在源里找到且元素数一致。**同时暴露并修正**：
Qwen4 没有独立的 `model.language_model.norm`，最终 norm 就是
`hyper_connection_mixer.hc_norm`；`Qwen4Model` 已删除多余的 `norm` 槽。

**TP2 loader 已接（同日）**：

```text
Qwen4Cfg::sharded(slice_id, world)         # q/kv heads + GDN heads + MoE inter
Qwen4BankSource::new_sharded              # gate/up 切 out 行、down 切 in 列
load_qwen4_dir(ctx.shard=2, slice_id=…)    # 本地模型 + 分片 bank + eval_load
```

- bank 的虚拟键打 `Replicate`，由 `Qwen4BankSource` 自己交付本地窗口，
  通用 `build_shard_pass` 不再按行/列直切；
- Qwen4 GDN 的 `in_proj_qkv` / `in_proj_z` 补了规则（此前会静默落 Replicate）；
- MoE down 输出打 `UniformRow`，解释器在 combine 前 allreduce；
- 布局门：shard **0/1、0/2、1/2** 三档各 **1125 wants / 240 banks** 全命中；
- 真机装载：**rank0 1125 键 / 18.95 GiB / 40 层 / 176s**（单张 3090 Ti 24G
  内装下半个 TP rank，不 OOM）。

单卡结论（硬账）：

```text
官方 FP8 全量文本 ≈ 37.9 GiB（rank0 18.95 × 2）> 24 GiB
AWQ INT4 文本常驻 ≈ 24.85 GiB > 24 GiB（且 PLE/KV 另算）
⇒ 单 3090 不可行；TP2 是目标路线。AWQ 留给 2×3080 20G / 大 KV 第二期。
```

**engine 已接（P0，2026-12-04 晚）**：

```text
CausalModel trait                 Qwen35 Model / Qwen4Model 共用声明面
ModelLoader::load_qwen4           Qwen4 专用装载（不经过 Qwen35 ModelSource）
ModelFormat::Qwen4 + QuantScheme::Fp8 + LoadArm::Qwen4Fp8
profiles/qwen4-35b-a3b-3090-tp2.toml  8136 / TP2 / eager
```

真机：

```text
两 rank 各 used=19962 MiB；装载 152.69s / 40 层
prefill 完成 154.52s，产出 token="P"
HTTP /v1/chat/completions 200（prompt 27 / completion 1 / "DE"；PLE off smoke）
```

**当前 `qwen4_ple=false`（P0 smoke）**：PLE P4 未接，输出非官方语义；
QSA 仍只算当前 chunk（`ctx.kv` 未消费），decode/多 chunk 不可用。
`--check` 通过（2048/40/10/2/256/1048576）。

---

## 7. 真 checkpoint bank 门（2026-12-04 深夜三段）

合成数据门只能证明算术；**bank 布局 / 128×128 块缩放网格 / expert 拼接顺序**
必须拿真权重验。新增两件：

```text
crates/models/src/layers/moe/dump_bank.py     # 官方 ckpt → bank 原始字节
crates/kernels/tests/moe_expert_real_bank_probe.rs
```

`dump_bank.py` 用 awq-forge 的 venv（torch + safetensors）读 layer L 的前 N 个
expert，按 expert 主序拼成 `gate/up/down.bin`（e4m3 原始字节）与
`*_scale.bin`（f32 块网格）。探针读这些字节 → 跑 grouped GEMM 与 GEMV →
对照**同一份字节**的 CPU 参考（逐元素 `e4m3 × scale`）。

实测（Qwen4-35B-A3B-FP8 层 0 / 4 experts / 每 expert 3 token）：

```text
[real gate gemm] rel=3.62e-4   [real gate gemv] rel=3.27e-4
[real down gemm] rel=2.84e-4   [real down gemv] rel=2.14e-4
```

这一步同时锁死了三件事：

1. `weight_scale_inv` 是 `[out/128, in/128]` 行主序（**不是转置**）；
2. bank 行序 = expert 主序（与 `Qwen4BankSource` 的 `copy_native_into` 一致）；
3. 真 e4m3 的 normal/subnormal/大值分布下核的位转换无系统性偏差。

跑法：

```bash
cd packages/owl/tools/awq-forge
.venv/bin/python ../../../owl-worktrees/qwen4-35b-a3b/crates/models/src/layers/moe/dump_bank.py \
  --ckpt ../../../../models/Qwen/Qwen4-35B-A3B-FP8 --layer 0 --experts 4 --out /tmp/qwen4_bank
cd -
OWL_MOE_BANK_DIR=/tmp/qwen4_bank OWL_TEST_DEVICE=41:00.0 GDN_TRITON_BUILD=0 \
  cargo test -p owl-kernels --features device --test moe_expert_real_bank_probe \
  -- --test-threads=1 --nocapture
```

---

## 8. 真几何单层预算（`moe_step_bench`）

按官方几何 `E=256 / K=8 / H=2048 / I=512` 串起一层专家段
（gate/up → silu·mul → down），bank 只分配不填（数值不参与）：

| 档 | 槽数 | 单层 | ×40 层 |
|---|---:|---:|---:|
| decode（T=1，8 expert 各 1 token） | 8 | **80 µs** | **3.20 ms/token** |
| prefill（T=2048，每 expert 64 token） | 16384 | 2.54 ms | **20.2 ktok/s** |

单卡 3090 Ti；TP2 下每 rank 的 expert 行数减半（intermediate 切半），
权重字节数同比下降。含 router/dispatch/combine 的单层总账另计
（那三段在 `moe_router_probe` / `moe_dispatch_probe` 里量）。

跑法：

```bash
OWL_TEST_DEVICE=41:00.0 GDN_TRITON_BUILD=0 cargo test --release -p owl-kernels \
  --features device --test moe_step_bench -- --nocapture --test-threads=1
```
