# Spark-X2.6-4B INT4（W4A16）适配实录 —— 立案与现场（未结案）

> 2026-12-03 深夜。目标：用官方 `XHToken/Spark-X2.6-4B-INT4`（compressed-tensors
> 混合精度）让 4B 的 decode 从 f16 的 68 t/s 起飞。
>
> **2026-12-03 结案（可用）**：根因 = 统一 W4 plan 把官方特意保留的 **W8 out_proj**
> 现量化成 W4（单层 rms/sig 8~9%，36 层叠加崩坏）；修法 = **逐键 plan**
> （out_proj/g_proj 钉 F16，其余 W4A16Awq）。修后连贯，**decode 124.3 t/s（1.82×）**。

## 1. 官方检查点是什么（逐字节实测）

```text
XHToken/Spark-X2.6-4B-INT4  单文件 3,411,522,856 B；CT 0.18 mixed-precision
group_0  pack-quantized W4 g32 非对称（scale BF16/F32 混用, zp 物理 **int4**）
         targets: self_attn.q_k_v_proj（融合 q|k|v）, mlp.{gate,up,down}_proj
group_1  int-quantized W8 channel-sym  self_attn.out_proj（I8 + f32[row]）
lm_head  int-quantized W8（separate_int8_lm_head=true；与 tied embedding 分开存）
ignore   g_proj / norms / embedding（BF16）
config   tie_word_embeddings=false（量化器把 int8 头独立存 ⇒ 不是基线的 tied）
```

关键布局（与本文所有对拍同源）：

```text
weight_packed      [out, in/8]  I32  沿 in LSB-first 每 int32 八个 nibble
weight_scale       [out, in/32] BF16/F32（down_proj 是 F32）
weight_zero_point  [out/8, in/32] I32 **沿 out 每 int32 八个 4-bit**（zp_dtype 写 int8 是误导）
weight_shape       [2] I64（[out,in]）
反量化：w = (q_unsigned − zp) · scale   —— 与 BF16 源 cos 0.9957（gate_proj）
```

## 2. 已落地

- `tools/awq-forge/scripts/reshape_spark_int4.py`：**零重算**整形
  - `q_k_v_proj` → `q_proj/k_proj/v_proj`（out 行 4096/1024/1024；zp 行 /8 对齐）
  - `out_proj` W8（I8×scale）→ BF16
  - `mlp.gate_proj ⊕ up_proj` → `gate_up_proj`（gate 在前，与 `Mlp::forward` 的 slice 一致）
  - 丢弃独立 `lm_head`（回到 tied embedding）；`q_norm/k_norm = ones`（Spark 无 qk-norm）
  - `config.tie_word_embeddings = true`；F32 scales → BF16（引擎 CT 只认 2 字节源）
- 产出：`models/XHToken/Spark-X2.6-4B-INT4-owl`（4.2 GiB；含 gate/up 与 gate_up 两份）
- 引擎：
  - `SparkFamily::validate_kind` 接受 Awq；`build_model` 接受 `W4A16Awq`
  - `SparkConvention::layer_key` 支持量化后缀（`.packed_raw/.qweight/...`）
  - `gate_up_proj` 键映射；**头单独走 `intent.head`**（否则 tied 头被塞进 W4 臂）
  - 新注册档 `spark-x2.6-4b-int4`（format=Awq, quant=w4a16, weights 3.6GiB 保守）
  - `profiles/spark-x26-4b-int4-4080.local.toml`

## 3. 实测

```text
装载   quant=W4A16Awq，weights=2813.2 MiB（out_proj 被装载期 RTN 成 W4）
std    prefill 9030 t/s（f16 8678）· decode **137.1 t/s**（f16 68.4，2.0×）
短问   ✗ 复读机（"sog sog..." / "_(_(_("），32k needle ✗
```

## 4. 已排除（二分矩阵）

| 变体 | 内容 | 结果 |
|---|---|---|
| **DQ**（全反量化回 BF16，SafeTensors 档） | 官方权重 + 我们的反量化公式 | **连贯**（"Hefei"）⇒ 权重/公式无罪 |
| 主 INT4（qkv+mlp CT, out f16） | Awq 档 | 乱码 |
| 主 INT4 + `cuda.graph=false` | 排除图 | 乱码 |
| 主 INT4 + `[load] repack=cpu` | 排除设备重排 | 乱码 |
| V1（**仅 mlp** 走 CT，其余 f16） | 排除 qkv | 乱码 ⇒ **MLP 的 CT 路径可疑** |
| V2（仅 qkv 走 CT） | 未跑通：merged `gate_up_proj` 的 F16→W4 RTN 报
  `qweight: 元素 6553600 != 期望 6553600`（两边同一数字 ⇒ 报错信息自身有 bug） |

**结论**：引擎的 **W4A16Awq（marlin CT）装载/装箱**在这份检查点上产出错值；
装配期 `marlin_gemm_w4a16_awq` 自检（自家 packer + 合成矩阵）在 sm89 是**过**的。
所以问题在 **"读真 CT 检查点 → 装 B"这一段的约定**，或 **merged gate_up 的段语义**，
不是核本身，也不是权重/公式。

## 5. 下一步（按信息量排序）

1. **单层 parity 测试**（最直接）：同一 `Linear` 分别以 `W4A16Awq`（marlin）与
   `F16`（源侧 `dequant_u4_awq_f16_bytes`）装载同一份 CT 权重，固定 `x` 比输出。
   - 两者一致 ⇒ 装箱没问题，问题在 **模型接线**（如 gate_up 段/perm）。
   - 不一致 ⇒ 装箱/reader；再拿 `unpack_zp_ct`/`pack_scales` 逐步对拍。
   落点：`crates/models/src/layers/linear.rs` 的 `#[cfg(test)]`（仿
   `gpu_w4a8_matches_w4a16_on_real_layer`），env 指 `Spark-X2.6-4B-INT4-owl`。
2. **merged gate_up 段语义**：`with_segments_for("gate_up_proj", [inter, inter])`
   在 marlin 的 **scale perm** 上是否要求"分段各自 perm"（10240 是 64 的倍数，
   理论上全局 perm 与分段一致；若实现把段当边界，则这里会错）。
   验证法：临时让 MLP 走 **非 merge**（gate/up 两条）量化——若连贯，即段语义问题。
3. **头按用户定调走 Q8**：官方那份 `lm_head.weight` I8 + f32[row] 正好是引擎
   `HeadQuant::Int8` 的布局；需要 untied（`tie=false` + 保留 embedding f16 副本）
   + 让 AWQ 源直接供 `i8q/i8s`（现在只做"从 bf16 源现算"，要加"读现成 I8"一条）。

## 6. 回滚/现状

- 8138 已恢复 **f16 生产档**（`Hefei`，decode 68.4 / prefill 8678）。
- INT4 档可随时以 `profiles/spark-x26-4b-int4-4080.local.toml` 起（会快 2×，
  但当前输出不可用；**别拿它对外**）。
- 改动未提交（在 `feat/spark-x26-4b` 工作区，属 W4 适配线）。


---

# 7. 定谳与修复（2026-12-03 深夜）

## 7.1 根因

单层 parity（同一层 CT 三件套 vs 其逐元素反量化参考）全部 cos 0.999999：

```text
gate_proj / gate_up_proj / down_proj / q_proj   rms/sig ≈ 1.4e-3
```

于是把范围扩到 `out_proj`：**rms/sig 8~9%，cos 0.996** —— 这就是坏因子。
官方 INT4 的 `out_proj` 是 **W8**（比主干高一档），而 owl 的 AWQ 装载是
**统一 plan**，f16 源会被装载期 RTN 成（对称）W4。36 层每层 8% 的残差噪声
叠加 ⇒ 复读机/乱码。V1（只量化 MLP）、旧主档（out f16）都栽在同一处，
所以表现一致。

## 7.2 修法：逐键 plan

`crates/models/src/formats/family/spark.rs` 新增 `SparkCtPlan`（`PlanTable`）：

```text
self_attn.out_proj.*  ⇒ F16   （保留官方 W8 反量化后的 f16 精度）
self_attn.g_proj.*    ⇒ F16   （out=16，本就不该进 marlin）
其余 Linear           ⇒ W4A16Awq
```

`build_model` 在 `W4A16Awq` 档改用 `PlanSource::keyed(&SPARK_CT_PLAN, ...)`；
整形脚本相应把 `out_proj` 输出成 **BF16 `.weight`**（不再是 packed）。

## 7.3 修后实测

```text
装载    weights 3324.3 MiB（out_proj f16 0.75G + W4 主干 2.6G）
短问    'Hefei'  ✅
32k     needle 冷 4.2s RETRIEVED · 复跑 cached=32032 / 0.2s RETRIEVED
std     decode 124.3 t/s（min 119.7 / max 127.2；f16 68.4 ⇒ **1.82×**）
        prefill 9029 t/s（f16 8678）· TTFT@8k 861ms（持平）
8k id   1~11 步与 HF 全等；step 12 近局翻转（预 maxΔ ~1.0~3.0）——
        **这是 4-bit 的预期**（id 级门用于换核，不用于量化档）
```

## 7.4 Q8 头（已落，2026-12-04）

按用户口径"head 最多 Q8"：

- 整形脚本 `--head q8`：官方 `lm_head.weight`(I8 × per-channel f32) 反量化回
  BF16 写入 `lm_head.weight`，`config.tie_word_embeddings = false`（untied）；
- 注册档 `spark-x2.6-4b-int4` 的 `head_quant = RtnInt8Row`（**单一真源**；
  profile 里的同名键与它一致）→ 引擎装载期把该 bf16 头压成 **per-row int8**
  （`owl_gemv_i8w_*`）；
- 结果：weights **3644.8 MiB**（embed f16 0.67 + head int8 0.34 + W4 主干 2.6）；
  **std decode 131.0 t/s**（min 125.9 / max 134.5；Q8 之前 124.3，f16 68.4 ⇒
  **1.92×**）；prefill 9055 持平；32k needle 冷 4.2s / cached 32032 0.2s 均过。

## 7.5 out_proj 保官方 W8（已落，2026-12-04）

- 共享 `Linear` 新增 **`QuantPlan::I8W` 臂**（per-row int8 权重；键 =
  `{base}.i8q/.i8s`，源从 bf16 `.weight` 现算，与 int8 头同一条派生器）。
  **plan 门控**：只有 `Linear::new(..., I8W)` 才定形；Qwen 的 plan 仍是
  F16/W4A16Awq，走原分支（`linear.rs` 的 f16/marlin 路径逐字未动）。
- **混合**（关键取舍）：`m ≤ 16` 走 int8（decode），`m > 16` 走 **f16 备份**
  （prefill）。原因：引擎没有大 m 的 int8 GEMM，mt 核是 dp4a——
  纯 int8 实测 **decode 142.2 / prefill 6099（-33%）**；混合后
  **decode 141.1 / prefill 9016**，代价 = f16 备份 +0.36GB。
- Spark 侧只改 `SparkCtPlan`：`self_attn.out_proj` ⇒ `I8W`；键约定后缀表加
  `i8q/i8s`。

最终号（同一档）：

```text
weights 4005.2 MiB
std     decode 141.1 t/s（min 134.8 / max 145.4）· prefill 9016 · TTFT@8k 860ms
        f16 基线 68.4 / 8678 ⇒ decode **2.06×**，prefill 持平
32k     needle 冷 4.2s RETRIEVED · cached=32032 / 0.2s RETRIEVED
短问    'Hefei' ✅
```

## 7.7 W8A16 的 M 分块核（f16 备份退役，2026-12-04）

**动机定谳（先算数再动刀）**：out_proj `[2560, 4096]`，m=8192 时
- compute = 2·8192·4096·2560 ≈ 0.17 TFLOP/层 ⇒ 36 层 ≈ 6.2 TFLOP
- memory（f16 备份）= m/16 遍 × 21MB × 36 ≈ **96 GB** ⇒ 比 compute 更贵
所以 prefill 是**带宽受限**，把 int8 权重的大 m 路径补上是有实际收益的，
不是纯省显存。

**不新写 GEMM、不改模型格式、不重新量化**：
- 现有 `gemm_i8w_a16_tc`（W8A16，M=16）与 Marlin **同一套算术**（HBM 读压缩
  权重 → shared → MMA fragment 寄存器里展开 → f16 Tensor Core），缺的只是
  M 分块；`GEMM_W4A16_AWQ` 的 4-bit 打包布局装不下 8-bit（16 nibble/word），
  所以"直接吃现有 Marlin"不可行，但**也不需要把模型改回 W4**。
- 新增 `owl_gemm_i8w_a16_tc_mt_{f16,bf16}`（同文件、同契约、同 `i8q/i8s` 键）：
  **BM=64（4×m16）/ BN=64 / BK=64 + 双缓冲 cp.async**，静态 shared ≈36KB；
  8 warp 各管 8 行 N，B fragment 每 k16 只解包一次、4 个 M tile 共用
  ⇒ 权重读量从 `m/16` 遍降到 `m/64` 遍。
- `linear.rs` 三档分流：`m==1` GEMV / `2..=16` 单块 TC / `>16` MT；
  `layout` 里**删掉 f16 `w` 声明**（真备份退役），`is_f16_direct` 加
  `i8q.is_none()` 门（防止旁路把毒值当 f16 读）。

**门**（`crates/kernels/tests/gemm_i8w_a16_tc_mt.rs`，3/3 绿）：
```text
tok16   MT(mt0) vs 单块核                不等=0        （逐位，K_TILE 64 vs 128 无影响）
tok64   vs 两次 tok32                    不等=0        （grid.y 的 M 边界不串行）
tok37   vs CPU f32 参考                  max|差|=2.4e-4（量级 ~6e2）
        37..63 行毒值（NaN）未被写        泄露=0
```
> 踩坑：`mma.m16n8k16.f32.f16.f16.f32` 的累加器是 **f32**，写成 `int` +
> `"+r"` 会把 float 位型当整数看（输出全 ±inf）；正确是 `float` + `"+f"`。

最终号（`profiles/spark-x26-4b-int4-4080.local.toml`）：

```text
weights 3285.2 MiB（4005.2 → −720 MiB）· 进程 5180 MiB
std     decode 141.4 t/s（min 135.1 / max 145.3）· prefill avg 8697
        prefill@4096 9379 / @8192 9190 · TTFT@8k 892ms
        ⇒ decode 持平（141.1 → 141.4），prefill 持平略优
32k     needle 冷 4.3s RETRIEVED · cached=32032 / 0.2s RETRIEVED
短问    'Hefei' ✅（reasoning 462 tok + 正文，连贯）
```

## 7.8 模型档位归零：磁盘 −1.68 GiB，显存零冗余（2026-12-04）

**用户裁决**：不要再"两套权重共存"，按官方 INT4 的精度类型一步到位
（config 的 `quantization_config` 说得很清楚：一层要么 int4，要么 int8）。

### 先算账（旧整形档 4.802 GiB vs 官方 3.177 GiB，多出 1.625 GiB）

| 冗余项 | 每层/单项 | 合计 | 性质 |
|---|---|---|---|
| `mlp.gate_up_proj` 三件套 | 28.9 MiB × 36 | **1.02 GiB** | 纯磁盘：**Spark 族根本不消费它**（MLP 是 gate/up 两条 Linear；装载器实测要 `mlp.gate_proj.packed_raw`） |
| `out_proj.weight` BF16 中间态 | 20 MiB × 36 | **0.70 GiB** | 装载期反量化→再 RTN 压回 int8 = 两次舍入 |
| `lm_head.weight` BF16 中间态 | 640 MiB | **0.63 GiB** | 同上（官方头是 MSE 校准的 int8，被我们压成 RTN 又舍一次） |

### 改法（不动模型格式语义，只删中间态）

1. **整形脚本**（`tools/awq-forge/scripts/reshape_spark_int4.py`）
   - `out_proj`：官方 `weight`(I8) + `weight_scale`(F32) **原值直译**成引擎的
     `{base}.i8q` / `{base}.i8s` 两键（形状/对称性/scale 语义逐字相同，零重算）。
   - `lm_head`：同上（`lm_head.i8q` / `lm_head.i8s`），保留官方 MSE 校准的 int8。
   - **不合并** MLP；源若带 `gate_up_proj` 则删掉。
   - 结果：`4.802 → 3.122 GiB`（官方 3.177，差 0.055 = qkv 拆分的 3×shape
     + q_norm/k_norm ones + zp 打包边界）。

2. **装载器**（`crates/models/src/formats/awq.rs`，共享面但**纯增量**）
   - `resolve`：`.i8q/.i8s` **源直供优先**（源里有就 `Resolved::View` 直读，
     没有才回落到"从 bf16 现算"的旧路）—— 旧档（`--head tied`、无 i8q 键）零影响。
   - `is_derived_key`：`.i8q/.i8s` 仅当源缺键时才算派生。
   - `native_dtype` / `convert_chunk_into_bytes`：认 I8 / F32 同宽直拷（纯 memcpy）。

### 显存逐项对账（3285.2 MiB，改前改后**分毫不动**）

| 项 | 精度 | 显存 | 官方要求 | 判定 |
|---|---|---|---|---|
| embedding | F16 | 640 MiB | BF16（未量化） | ✅ 同宽 |
| lm_head | int8 per-channel | 320 MiB | int8 channel-sym + MSE | ✅ 现在是**官方原值** |
| q/k/v / gate / up / down | W4 g32 asym | 2232 MiB | pack-quantized 4bit g32 | ✅ |
| out_proj | int8 per-channel | 360 MiB | int-quantized 8bit channel | ✅ **官方原值** |
| g_proj | F16 | 2.8 MiB | 不在量化组 | ✅ |
| norms / q_norm / k_norm | F16 | ~0.4 MiB | BF16 | ✅ |

⇒ **显存端没有重复装载、没有中间态**：每一份都是官方 `quantization_config`
点名的精度。之前那 0.75GB 的 f16 备份（§7.7）与这次的 1.68 GiB 磁盘中间态
都是"转换没做完"，现已清零。

### 实测（`profiles/spark-x26-4b-int4-4080.local.toml`）

```text
模型文件  3.122 GiB（4.802 → −1.680）· 官方 3.177 GiB
显存      权重 3285.2 MiB · 进程 5148 MiB（不变）
std       decode 142.2 t/s（141.4 → +0.6%，噪声内）· prefill avg 8679（持平）
32k       needle 冷 4.3s / cached 32032 0.2s，均 RETRIEVED
短问      '合肥' ✅
```

> 顺手修：`spark_ct_layer_matches_f16_dequant` 的 `gate_up_proj` 用例换成
> `k_proj`（Spark 族没有合并臂；`gate_up_proj` 只属于 Qwen3.5）。

## 7.9 融合 QKV：decode +6.4%（2026-12-04）

**归因先行**（`perf,cupti` + `perf_level=gpu`，CUPTI 图内逐核）：

```text
decode 7.13ms/步（GPU 6.37 + host 空隙 0.76）
  marlin W4A16 ×216（36层×6）  3.60ms  50%   1963MB → 545GB/s
  int8 GEMV ×37（out_proj+head）1.12ms  16%
  FI attention ×36             0.32ms   4%
  rope ×72                     0.28ms   4%
  其余核                       0.47ms   7%
prefill 7877tok/946ms（GPU 780ms = 82%）
  marlin ×2181                 544ms   57%   53.5TFLOP → 98 TFLOPS
  int8 MT GEMM ×324            96.5ms  10%
  FI prefill attention ×327    90.9ms  10%
  H2D（页清零序等待）           66ms    7%
```

**根因**：官方 CT 档的 `self_attn.q_k_v_proj` 是 **q|k|v 三段一个矩阵**
（`quantization_config.group_0` 的 target 就是它），整形脚本却把它拆成三条
Linear ⇒ decode 每层 6 个 marlin GEMM，其中 `k_proj`/`v_proj` 各只有
**1.25 MB** —— 这个尺寸的 GEMM 全程被启动/尾部支配（实测 ~75 GB/s）。

**改法**（不是新算法，是恢复官方形态）：
- 共享 `Attention` 新增 `qkv_proj: Option<Linear>` + `qkv_project()`：
  一次 GEMM（out = q_rows + 2·kv_rows）+ 三次 `narrow_strided`。
  decode `T == 1` 命中 `slice_view`（**零内核零拷贝**）；批处理走物化。
- `ModelSpec.fused_qkv`（默认 false）+ **键面探测**：
  `formats::spec::from_ckpt` 若见 `layers.0.self_attn.q_k_v_proj.{weight,weight_packed}`
  就置 true ⇒ BF16 源/老整形档逐字不变。
- `Attention::layout` fused 时**不声明** q/k/v 三槽（零分配）。
- 整形脚本不再拆 `q_k_v_proj`。

**实测**（同一档 4080 / 8138 / ctx 32k）：

```text
              before      after
decode avg    141.4       149.8 ~ 150.5 t/s   (+6.4%)
decode min    135.1       143.6
prefill avg   8697        8720               (持平)
prefill @8k   9190        9106~9355
TTFT @8k      892ms       900ms              (持平)
weights       3285.2 MiB  3285.2 MiB         (不变)
模型文件      3.122 GiB   3.111 GiB          (qkv 少 3×shape/padding)
32k needle    冷 4.3s / cached 0.2s 均 RETRIEVED
短问          '合肥' ✅
```

### 7.9.1 同案修掉的质量 bug：多余的 qk-norm（2026-12-04）

整形脚本早先为了让 `AwqSource` 满足键面声明，给 36 层落了
`q_norm.weight = k_norm.weight = ones`。但 `formats::spec::from_ckpt` 的
`qk_norm` 是**按键面探测**的 ⇒ 这两把 ones 把它判成 `true`，前向于是多跑
两次 RMSNorm —— 而**官方 Spark 根本没有 qk-norm**（`modeling_spark.py`
里只有 `input/post_attention_layernorm` 与 `norm`，权重里也无这两把），
且注释早就写明「RMSNorm 即使 gamma=1 也会除以 RMS，不是恒等」。

修法：
- `Attention::layout` 只在 `self.qk_norm` 时声明 q_norm/k_norm（其余族
  的键面不变；BF16 源本来就没有这两把键）。
- 整形脚本不再落 ones ⇒ 整形档键数 **832 → 760，与官方逐键一一对应**。

顺带收益（decode 每步少两次 per-head 归一化，融进 `qkv_norm_rope_insert`）：

```text
decode avg   149.8 → 155.1 ~ 155.6 t/s   (再 +3.5%)
累计         141.4 → 155.6 t/s           (+10.0%)
```

## 7.10 prefill 归因收口：marlin 已贴峰值，瓶颈在 chunk 边界（2026-12-04）

### 10.1 marlin 的 m 档实测（`marlin-cfg` 白名单 + debug 级）

807 tok 的 prompt 被切成 **768 + 32 + 7** 三段 GEMM，m 档选择：

```text
m=768  n=6144  k=2560 -> tk=64 tn=256 th=256 m_blocks=4 blocks=80 par=16
m=768  n=10240 k=2560 -> 同上                     ← 满配大 m 档
m=768  n=2560  k=10240 -> 同上                     par=128
m=7    n=10240 k=2560 -> tk=64 tn=128 th=128 m_blocks=1 m8=1   ← m8 小档
```

按调用数加权反推：m=768 的 gate 调用 ≈ 249 µs（40.3 GFLOP）⇒ **~162 TFLOPS
（f16 峰值 200 的 81%）**。542 ms 的 marlin 总账**基本无水分**——之前
"98 TFLOPS"的均值是被 m=32/7 的小尾巴拉低的（那两段只算 39 行却各读一遍
全量权重，合计 ~8 ms/请求，1% 级）。

### 10.2 chunk 大小 A/B（唯一可调的量）

同 prompt 冷跑（唯一 seed，避免前缀缓存）：

| prefill_chunk | 6.3k tok | 8.4k tok |
|---|---:|---:|
| 512 | 8113 t/s | — |
| 1024（生产） | 8758 | **9184** |
| 2048 | **9066**（+3.5%） | 9106（−0.8%） |
| 4096 / 8192 | ✗ `plan err -202 (T=4096)` | ✗ |

- 2048 只在 6.3k 档赢：chunk 数 7→4，边界少 3 次；
- 8.4k 档反输：`max_par=16`（n>4096）⇒ 2048 行要拆两轮，**权重读 ×2**，
  正好抵消边界收益；
- 4096 被 FI plan 的 T 上限硬拒。

⇒ **保持 `prefill_chunk = 1024`**。prefill 的 18% 空隙（946 ms 墙钟 / 780 ms
GPU）不是靠调 chunk 能吃的，需要 chunk 间流水线（`prefill_shadow` 只对
fp8 池有效，f16 档不可用）。

### 10.3 当前两侧的物理位置

```text
decode  7.13ms/步：权重 2.68GB ÷ 736GB/s = 3.64ms 是下界；实测 marlin 545GB/s、
        gemv_i8w 607GB/s、host 空隙 0.76ms ⇒ 已在 74–82% 带宽
prefill 8666 t/s：GPU 82%；marlin 162 TFLOPS（81% 峰值）；MT GEMM 90 TFLOPS
```

剩余空间只剩结构性手段（投机解码摊薄权重读 / chunk 流水线 / MT GEMM 加宽
~1.8%），单算子调参已到边界。

## 7.11 尾项（未做）

1. **真 AWQ**（纯检查点）：官方是 RTN；`awq-forge` 做 scale 搜索可提质，装载零改动。
2. **embedding 640 MiB**：官方 BF16 未量化；压 int8 可省 320 MiB，但偏离官方档且
   会动 logits 分布 —— 需用户裁决。
3. **BM=128 档**：静态 shared 会到 ~56KB，需 dynamic smem + opt-in；
   prefill 当前已略优于 f16 基线，收益边际（估算 ≤3% prefill），非必要。
4. **W8A8（int8 TC）**：算过账 —— 整机 prefill 收益 ≤2%，却要付 per-token
   激活量化税；已否决。
5. **运行时（非模型）**：KV 池 1330 MiB（32k f16，fp8 可省一半）、rope 表 ~50 MiB、
   reserve 1200 MiB —— 属于另一条河，不在"模型转换"账内。
