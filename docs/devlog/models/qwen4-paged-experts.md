# Qwen4 Paged Experts 落地实录（2026-12-05）

> 设计正本：`docs/arch/qwen4-paged-experts-设计.md`。
> 分支 `feat/qwen4-paged-experts`（基线 = `feat/qwen4-35b-a3b` 工作区快照）。

## 0. 一句话

routed expert 权重常驻 **pinned host（UVA）**，显存只留每层 **K 槽**；每步在
**设备上**做 LRU 落户 + H2D 搬页，再跑既有 grouped FP8 GEMM。输出与全驻留
**逐位一致**，图捕获面零 host 同步。

真机（2×3080 20G / 官方 FP8）：K=64 时 **8.5 GiB/卡**（全驻留档需要
≈19 GiB/rank），4 token greedy 输出 `PPF=` 与双 3090 全驻留基线**逐字相同**。

## 1. 交付

```text
crates/kernels/cu/elems/moe_paged.cu        6 核
crates/kernels/src/ops/elems.rs             KernelSpec × 6
crates/kernels/src/driver.rs                KernelPick × 6
crates/models/src/layers/moe/paged.rs       模型面 + 三层门
crates/models/src/layers/moe.rs             SparseMoe 双形态
crates/models/src/module.rs                 ForwardCtx.paged
crates/models/src/layers/qwen4.rs           attach_paged / blockers
crates/models/src/formats/qwen4_load.rs     load_qwen4_dir_paged
crates/engine/src/mem/expert_pool.rs        host store + 槽/状态 + seed（含读回门）
crates/engine/src/loader.rs                 load_qwen4_paged
crates/backends/iface/{contract,handle}.rs  DeviceClient::host_alloc
crates/shared/src/config                    [store.moe] enabled/device_slots
profiles/qwen4-35b-a3b-paged-3090-tp2.toml
```

## 2. 每层执行流（calltree）

```text
SparseMoe::forward (Paged)                      models/layers/moe.rs
  routed_forward_paged                          models/layers/moe/paged.rs
    x16 = cast                                  layers::cast_16
    logits = x16 · routerᵀ                      MatmulNt
    route = softmax → top-k → renorm            elems.moe_router_f32
    plan(ids)                                   elems.moe_paged_plan_f32
      ├─ 单波（T·K ≤ slots）：命中保留 + LRU 占空闲槽
      └─ 多波：resident 优先 → rank/K 分波（步末槽表 = 最后一波）
    for wave in 0..waves:                       # decode = 1；prefill = ceil(E/K)
      copy(plan|waves)                          elems.moe_paged_copy       # host → 槽
      slot_ids(dep=copy)                        elems.moe_paged_slot_ids   # expert → 槽/K
      offsets → dispatch                        elems.moe_offsets/dispatch
      gather(off[K])                            elems.moe_paged_gather     # 只搬命中位置
      gate/up = grouped GEMM(e=K)               elems.moe_expert_gemm/gemv
      act = silu(gate)·up                       elems.silu_and_mul
      ye = grouped down (+TP AR 标记)            elems.moe_expert_gemm
      unpermute(ye → merged[entry])             elems.moe_paged_unpermute
    combine_entries(merged, weights)            elems.moe_paged_combine    # 一次求和
```

依赖边（缺一就是并发错）：`plan → copy → slot_ids → offsets/dispatch/gather →
GEMM`；跨波 WAR 由 `copy.dep = 上一波 merged` 串起。两个核各带一个**不解引用**
的 `dep` 入参承担这条边（与 QSA 同律）。

## 3. 门（全绿；跑法见下）

```bash
# 合成权重 + 真权重单层（GPU 需 BDF；OWL_TEST_DEVICE 是 BDF，不是序号）
OWL_TEST_DEVICE=41:00.0 cargo test -p owl-models --lib 'moe::paged::gpu_tests' \
  --features owl-kernels/device,owl-kernels/cublas,owl-kernels/marlin -- --nocapture

# 真权重单层（官方 FP8；OWL_PAGED_LAYER/OWL_PAGED_SLICE 可换层/rank）
OWL_TEST_DEVICE=41:00.0 OWL_QWEN4_PAGED=64 OWL_QWEN4_FP8=<ckpt> \
  cargo test -p owl-models --lib 'moe::paged::gpu_tests::real' ... 
```

覆盖：

```text
E=8/K=2    T=1 单波、T=3 四波                 == 全驻留（逐字节）
同状态第二轮 T=1                              plan_count == 0（LRU 命中）
E=256/K=8  T=8（32 波）                       == 全驻留
E=256/K=64 T=8（单波、最多 64 miss）×4 路由    == 全驻留
E=256/K=64 T=12/16（2/4 波）                  == 全驻留
真权重：layer 0/1/20/39 × rank 0/1 × K=8/32/64 == 全驻留（同源字节）
原始 checkpoint oracle：槽 expert7 的 gate 行/down 列 == safetensors 原始字节
金丝雀：plan 核只许写 waves[0,E)，tail 64 U32 不变
```

## 4. 真机数据（2×3080 20G，官方 FP8）

```text
K=64: vram used ≈ 8.5 GiB/卡（live 16.1 GiB/rank）
      prompt 5 tok，GEN=4 → "PPF="（与 2×3090 全驻留基线逐字相同）
      加载：冷盘 ~2 min（host store 30 GiB/两 rank）/ 热盘 ~40 s
K=8/32: 同样 "PPF="；prefill+32 decode ≈ 30 s（与 K=64 同量级）
```

**当前瓶颈不是搬页**：K=8 与 K=64 的整模耗时相同 ⇒ Qwen4 eager 执行面
（QSA paged select / GDN / 无图）才是主成本。

## 5. 踩坑

1. **wave 清表越界（最贵的一坑）**：plan 核按 `OWL_PAGED_MAX_E=1024` 清
   `waves`，而 `waves` 是 `[E]` 块 —— E=256 时越界写 3 KiB 进相邻块。合成层门
   侥幸未炸（尾部块随后被重写），整模在 **K=64 单波** 下 logits 全 NaN
   （`logit_dump` 的 `k=0` 是证据）；K=8/32 多波因分配布局不同而幸存。
   修法 = 循环上界 `e`；回归 = 金丝雀 tail 检查（已验证：改回旧写法立刻红）。
2. **合成权重会把 `silu` 打进下溢**：整行负权重 + 大 x ⇒ `gate` 极负 ⇒
   `silu` 在 f32 里下溢成 0 ⇒ 对拍变 0==0 空证明。fixture 用正 e4m3
   (0x38..0x3B)、scale 0.002..0.006、x ±0.5。
3. **循环 oracle**：真权重单层门最初用「host store vs 全驻留」，两侧都走
   `Qwen4BankSource` —— 源窗口错了两侧会一起错。补了**原始 safetensors**
   oracle（inner 源直读 expert 7 的 gate 行/down 列）。
4. **seed 必须无条件可信**：单波命中路径不搬页，直接用种子字节。boot 期对
   6 段各读回 `min(4 KiB, 段长)` 与 host store 比对（常开门）。
   `gate_scale` 在 K=8 时只有 1 KiB —— 读回长度必须取 min（踩过一次）。
5. **`DeviceClient::host_alloc` 要三处齐**：契约默认（响亮拒）、`GpuClient`
   覆写（`cuMemHostAlloc(MAPPED|PORTABLE)`）、`DeviceHandle` 直通（loader 拿
   到的是 handle，不是 GpuClient）。
6. **`call_dst` 不建立 WAR 边**：copy → GEMM 的先后必须靠 `dep` 入参显式串；
   别指望"同一节点树按顺序发射"。
7. **`TensorOps::zeros` 的 disp 清零**：第一版打算加 clear 核；后来发现
   dispatch 把命中压实到 `[0, off[K])`，gather/unpermute 只看命中位置 ⇒
   根本不需要清零（已删掉一个核）。

## 6. 未决

- **图捕获**：核无 host 工作，但 `zeros`/分配在捕获窗内的行为未验；
  profile 先 `graph=false`。
- **命中率插桩**：`plan_count` 目前只有测试读回；下一步加全局 stats 块
  （plan 核 atomicAdd，步末一次 dtoh），才能扫 K/命中率曲线。
- **3080 W4A8**：AWQ-INT4 产物已在 `models/Qwen/Qwen4-35B-A3B-AWQ-INT4`，
  差 AWQ bank 源 + W4A8 grouped 核；本档先 FP8。
- **host store 装载提速**：30 GiB/两 rank ≈ 2 min（冷盘），可考虑
  `madvise`/批量预取或按层并行。

## 7. AWQ-INT4（g32）落地（2026-12-05）

分支 `feat/qwen4-paged-awq`（从 `feat/qwen4-paged-experts` 拉出）。目标 =
expert 字节减半（FP8 1.5 MB/expert-layer → INT4+scale+zp ≈ 0.89 MB），
20G 卡 **K=256 全驻留**。

### 7.1 calltree（前向）

```text
routed_forward_paged(paged.all_resident)
  route → ids/weights
  offsets(ids, E) → off[E+1]
  dispatch → gather → xe [T·K, H] F16
  gate  = moe_expert_gemm_w4a16(xe, off, slot.gate,  slot.gate_scale,  slot.gate_zp)
  up    = …（同）
  act   = silu_mul
  down  = moe_expert_gemm_w4a16(act, off, slot.down, …)  // TP role = row
  combine(ye, disp)
```

非驻留（K<E）时：plan → copy(9 段) → slot_ids(awq) → 每波 dispatch/GEMM →
unpermute → combine_entries；与 FP8 逐位门同构。

### 7.2 门

见设计卷 §12.3；本机跑法：

```bash
OWL_TEST_DEVICE=01:00.0 cargo test -p owl-models --lib \
  'moe::paged::gpu_tests::awq_' --features owl-kernels/device,owl-kernels/cublas,owl-kernels/marlin \
  -- --test-threads=1
OWL_QWEN4_FP8=<AWQ dir> OWL_QWEN4_PLE=0 OWL_QWEN4_PAGED=256 \
  OWL_QWEN4_TP_DEV_A=01:00.0 OWL_QWEN4_TP_DEV_B=C1:00.0 OWL_QWEN4_TP_GEN=4 \
  cargo test -p owl-engine --lib gpu_qwen4_35b_tp2_prefill --features … 
# 服务档：profiles/qwen4-35b-a3b-awq-paged-3080-tp2.toml（8137）
```

### 7.3 实测（release，2×3080，K=256）

prefill 913–720 t/s（512–2048）；decode 8.6–10.6 t/s（graph=false）/
20.3–7.8 t/s（graph=true，ctx 512–2048）；MoE 单层
2.5/4.0/5.8 ms（T=1/512/1024）。**GEMV 落地后 T=1 层时不变**（2.57 ms），
单 gate 节点 0.41 ms vs 纯 elementwise 0.065 ms ⇒ decode 主项 = 每层
~20 个节点的 eager 税，不是权重带宽。prefill 也不在 MoE（~20%）：
是 attention/GDN/shared + eager 节点税。⇒ 下一刀 = token graph。

### 7.4 坑

设计卷 §12.5（七条）。最贵的两条：**nibble 不是 q-8 补码**、
**scale/zp 单缓冲被下一 tile 覆写**。

### 7.4.1 图与基座（2026-12-05）

- `feat/qwen4-35b-a3b` 的 `3d88e91d`（QSA/PLE 步表 + decode 图槽）已在基座；
  本分支 rebase 到该分支 tip（`80cd85a0`）；
- profile `graph=true`：**decode 2×**（512 ctx 10.6→20.3 t/s），无降级；
- 图回放后 decode 随 ctx 下降（20.3→7.8 @2k）⇒ 余下是 QSA/GDN 核；
- HC `block_inject` 修复（`e8200a27`）后输出连贯（" important; it is"），
  旧乱码与 PLE 无关。

### 7.4.2 PLE 表 mmap（2026-12-05）

- `[store.ple] table = "mmap"`：直接 mmap 检查点 128 个 F8 shard，
  不复制/不 pin（省 19 GiB pinned + 装载 21.9→2.0 s）；
- 查表改为 host gather（`T×heads` 行）→ f16 → `htod` 进 `ple_emb` 槽；
- 门：`emb` 48 行 × 128 维与检查点逐位一致（pinned/mmap 双档）；
  合成 2 shard 单测；整模 PLE on 出连贯文本；
- 代价：PLE on 的 prefill 667/499 t/s（off 908/879），decode 21.2/12.6；
- 注意：整模 PLE 冒烟文本逐次不同（同档重跑亦不同）——`emb` 已逐位，
  变量在下游 conv 状态/会话初始化，另案。

### 7.4.3 MoE 路由性能 + 召回（2026-12-06）
- **router matmul 是 MoE 的 GPU 头号热点**（T=1024 2.82ms/层 = 61%）：
  旧 `owl_matmul_nt_f32` 是一线程一输出的标量核。新核
  `owl_router_matmul_nt_f32`（64×64×16 + 4×4 寄存器累加）→ **0.186ms**
  （15×），layer 9.06→6.44ms；与旧核**逐位一致**（同 k 升序求和）。
- T<128 仍走旧核（tiled 的 64 行 tile 在单 token 下空转）。
- 逐核账（`OWL_GPU_PROF=1 OWL_AWQ_PROF=1`，release，单层）：
  T=1024：GEMM×3 1.34ms / gather 0.23 / router 0.19 / combine 0.07；
  T=1：GEMM×3 0.21 / router 0.07 / 其余 ≤0.014。
- gather 16B 向量化：T=1024 0.226→0.139 / T=512 0.114→0.067 ms。
- **召回**：`[store.moe] evict = "lru" | "lfu"`；LFU 用 `hits[E]`
  （1024 步减半）当第一键、lastuse 当第二键。合成偏斜门 LRU 65 / LFU 61
  miss（60 步，E=32/K=4）。真实档等插桩。

### 7.4.4 prefill 逐核对照 + 两刀（2026-12-05，nsys）

全卷见 `docs/bench/qwen4-35b-a3b-prefill-owl-vs-strata-2026-12-05.md`。

- **口径**：Strata 0.1.74 单 3080（IQ4_XS，3129 tok/s，650 ms busy / 2117 tok）
  vs owl 双 3080（AWQ K=256，1952 tok）；两边按 **µs/token/卡** 比。
- **定谳**：模型数学已打平 Strata —— MoE 132 vs 118 µs、dense-GEMM 43 vs 67、
  hyperconn 14 vs 33。差距 99% 来自三处非数学开销：QSA attention（8×）、
  TP all-reduce（Strata 单卡没有）、HC concat 列栈（Strata 没有）。
- **刀①`owl_concat_cols_v8_f16`**：一 half/线程 + 每元素两次整数除法 ⇒
  32768 个小 block、19 GB/s。改 16 B 向量档（driver 按 `d%8==0` 选档，
  否则回落）：**1.837 → 0.277 ms/次（6.6×）**，全模型 556 → 83 ms。
- **刀②`owl_qsa_sparse_attention_paged_warp_f16`**：旧档一 block 一 (t,h)，
  **每 key 9 次 block 同步**的森林归约 ⇒ 24–36 ms/层/卡。改 warp-per-head
  （block 256 = 8 warp，lane 持 8 维、16 B 访存、每 key 8 FMA + 5 步
  `__shfl_down`、零 block 同步）。**只对 T ≥ 2 选档**，decode 仍走旧核
  （图捕获/bitexact 锚不动）。合成 A/B：**15.95 → 1.37 ms（11.7×）**，
  2 M 输出里 277 个末位不同、max_abs 1.9e-6。全模型 1429 → 127 ms。
- **总账**：prefill **766 → 1276 tok/s（+67%）**；GPU busy 4749 → 2963 ms；
  每 token 每卡 1216 → **759 µs**（Strata 307）。window 2×1024 chunk，
  视登记 1.9 s → 1.54 s。
- **修后热点**：TP all-reduce 1307 ms（44.1%，2.5 ms/次 × 480 次，
  载荷 4 MiB 按 13.2 GB/s 应 0.3 ms ⇒ 时间主要在等对端）→ 下一刀；
  其次 QSA indexer 472 ms（15.9%，同款逐 token + 每 (g,h) 8 次 sync + 串行
  O(gb·vis) top-k）→ 分块/并行排序。
- **门**：`concat_cols_probe`（两档 × T=1/5 × H=32/40/33 逐位相等 + 选档）、
  `qsa_paged_warp_ab`（合成 A/B + 计时）。**改动未提交**（工作区规则：不主动提交）。

### 7.5 下一步

1. ~~**W4A16 GEMV**~~（已落地并过对拍门；decode 墙钟未变 ⇒ 瓶颈不在核）。
2. **token graph**（捕获整步）：**实测后的第一优先** —— decode 每层 ~2.5 ms
   里绝大部分是节点税；prefill 也占 ~80%。
3. **命中率/搬页统计**：K=256 档为 0 搬页，本项只对 K<E 档有意义。
4. **全驻留免 host store**：K=E 时不必建 9.1 GiB pinned host（省 40 s 启动
   与 18 GiB RAM）；seed 可从 host 页直读后释放。
5. **CPU 专家分算**：K=256 已不搬页，CPU fallback 的收益只剩"省显存换
   ctx"；优先级下调。


## 8. 单卡 4080 SUPER：AWQ 全驻留 + CUDA Graph（2026-12-05）

### 8.1 档位

```text
profiles/qwen4-35b-a3b-awq-4080.local.toml
  4080 SUPER 32G / sm_89 / K=E=256 / PLE=true / graph=true / ctx 8192
  sm_89 构建: cargo build --release -p server \
    --no-default-features --features arch-sm89   # 独立 target-sm89
```

设备账（PLE=true）：

```text
experts(AWQ) 17.34 GiB host + 17.34 GiB 槽
dense/embed/lm_head 5.26 GiB
总 used ≈ 23.96 GiB / 32.76 GiB，free ≈ 8.2 GiB
PLE 表 19.1 GiB pinned host（零显存）
boot：eager 62.7s / graph 84.6s（含 PLE 表 19.7s + 图捕获 21.5s）
```

### 8.2 Graph 结论

`K=E=256` 走 resident 分支（不 plan/copy/slot_ids），**可捕获**：

```text
捕获态 = Captured
图 slab = 64 MiB
图内算子含 owl_moe_expert_gemm_w4a16_f16 / owl_hc_inject_f16 /
          owl_moe_paged_gather_f16 / owl_moe_combine_f16
```

同一 greedy prompt、32 token，eager 与 graph 文本**逐字一致**：

```text
IITheThePSNDANFNRRRDANARANDANDERRRDEDEDEDEDDERRR
```

短 prompt decode：**23.3 → 46.9 tok/s**（2.01×）。  
`K<E` 的 paged 图仍未验证，3090 档保持 `graph=false`。

### 8.3 单卡实测（4080，graph，release）

| prompt tok | TTFT / prefill | decode |
|---:|---:|---:|
| 49 | 88 ms / 557 t/s | **46.9 tok/s** |
| 674 | 368 ms / 1837 t/s | 24.9 tok/s |
| 1271 | 879 ms / 1449 t/s | 16.4 tok/s |
| 2638 | 2557 ms / 1033 t/s | 8.7 tok/s |

Graph 主要收 decode 节点税；prefill 与 eager 基本持平。  
对照 eager：674/1271/2638 的 decode 为 14.9/11.6/7.0 tok/s。

### 8.4 质量边界（重要）

本档 `qwen4_ple=true`，但输出仍是重复串；官方 FP8 双 3090 同 prompt
也是 `!!!!!!!!`（PLE=false 档）。⇒ 当前**不能把乱码归因于 AWQ**：
AWQ 与 FP8 都未过语义门，卡在 Qwen4 的协议/PLE/模型实现，不是本次
single-card AWQ 的独有回归。图/eager 文本逐字一致，说明 AWQ + graph
的**执行路径**是自洽的；语义正确性另立门。

### 8.5 复跑

```bash
# 4080 (sm89)
GDN_TRITON_PY=<triton-venv>/bin/python \
  CARGO_TARGET_DIR=target-sm89 ./target-sm89/release/server \
  -p profiles/qwen4-35b-a3b-awq-4080.local.toml --log-level info

# 3090 24G（K=160 paged，graph=false）
./target/release/server -p profiles/qwen4-35b-a3b-awq-paged-3090.local.toml
```

## 9. 单卡 4080：DFlash2 + HC 修复后的性能（2026-12-05）

### 9.1 关键正确性修复：HC block_inject 全行

`e8200a27`（HC block_inject 接线错位）此前不在本分支。旧实现是
`xn[c] @ W[c][c*H:(c+1)*H]`（只喂单 stream、单行权重）；HF 是
`2·sigmoid(W[c] · concat(xn[0..HC]) / HC)`。`hc_inject_f16` 融合核
也继承了这个错误，已改为**整条 HC*H 全行点积**。

效果：

```text
"What is 17*23?" -> "391"（此前乱码）
DFlash2 AL: 1.00 -> 3.00（单轮）/ 4.20（数学长答）
```

### 9.2 Qwen4 DFlash2 接线

```text
taps = 草稿 config.dflash_config.target_layer_ids = [19,23,27,31,35]
       (不再硬编码 27B 的 [5,19,33,47,61])
mask = 草稿 config.dflash_config.mask_token_id = 248077
tap 值 = 完成层输出的 4 条 HC stream 均值（SGLang Qwen4 capture 同义）

verify 图：QSA S=1/q_len=depth+1 表 + PLE ple_emb/ple_slots 槽
fold：CausalModel::fold_tree 默认口 + Qwen4 的 30 个 GDN 层实现
propose：DFlash2 ring + c0 图（Qwen4 头）
```

单卡 4080 全图捕获成功：

```text
session 64MiB + verify 64MiB + fold 64MiB + dflash 64MiB = 256MiB
vram used ≈ 25.1 GiB / 32.76 GiB
```

### 9.3 实测（4080，AWQ K=E=256，graph，PLE，DFlash2 d7）

| 域 | prompt tok | TTFT / prefill | decode | AL |
|---|---:|---:|---:|---:|
| 数学（17*23） | 49 | 80 ms / 620 t/s | 109.2 t/s（3 tok，短样本） | 3.00 |
| 数学长答 | 64 | 85 ms / 744 t/s | **113.5 tok/s** | **4.20** |
| 代码 | 39 | 69 ms / 565 t/s | 77.7 tok/s | 2.76 |
| 英文长文 | 51 | 78 ms / 654 t/s | 52.9 tok/s | 1.91 |
| 随机 674 | 674 | 353 ms / 1909 t/s | 33.4 tok/s | 1.80 |
| 随机 1271 | 1271 | 776 ms / 1642 t/s | 31.2 tok/s | 2.36 |
| 随机 2638 | 2638 | 2482 ms / 1064 t/s | 15.3 tok/s | 2.37 |

chunk 4096（2589 tok）：prefill 1099 t/s，与 2048 基本持平 ⇒
prefill 已是计算/attention 瓶颈，不是 launch/chunk 税。

**结论**：数学域 decode 已过 100 tok/s；prefill 约 1.9k（未到 3k）。
AL 域间差异大（1.8–4.2），长文/随机 prompt 仍会被 spec-degrade 降级。

## 10. 1.5× Strata 冲刺：HC 融合与 verify 归因（2026-12-05）

目标：Strata 同卡基线 prefill 3180 / decode 146 → **1.5× = 4770 / 219**。

### 10.1 已落地

```text
hc_mix_gate_f16      4×narrow + 4×GateMul + add + scale（11 节点）
                     → 1 发；`out = mean_c xn[c]·sigmoid(up[c])`
HC down             4×逐 stream matmul + 3×add
                     → concat [T,4H] + 1 发 matmul_nt
```

数学域 decode：**113.5 → 121–125 tok/s**，AL **4.17 → 4.63–4.81**；
代码域 77.7 → 83.7；随机 674 prefill 1909 → 1841（略降）。

### 10.2 nsys 归因（一次数学 spec 请求，最后 3s）

| kernel | calls | total |
|---|---:|---:|
| `owl_moe_expert_gemm_w4a16_f16` | 120 | **22.96 ms** |
| `Kernel2`（cuBLAS） | 435 | 8.23 ms |
| `owl_matmul_nt_f32` | 80 | 6.80 ms |
| `owl_qsa_sparse_attention_paged_f16` | 10 | 4.49 ms |
| `owl_concat_cols_f16` | 82 | 2.84 ms |
| `owl_gdn_recurrence_varlen_gqa_f16` | 30 | 2.63 ms |
| `owl_qsa_indexer_select_paged_f16` | 10 | 1.82 ms |

spec 轮 **36–38 ms**：verify **32–34 ms** / propose **3.2–3.5 ms** /
finish **3.3–3.9 ms**。verify 的 MoE GEMM 占 23 ms。

### 10.3 已试但无效：BM=16 小 M GEMM

verify 8 行走 BM=64 会补 56 行零，理论 compute 8×；实测 BM=16 变体
**没有收益**（verify 34 ms，数学 116 tok/s，代码 72 tok/s），
说明该 GEMM 是 **权重读取/延迟** 瓶颈而非补零 compute。
已回退 m16，保留 BM=64。

### 10.4 当前差距

| | Strata | 1.5× 目标 | owl 4080 AWQ |
|---|---:|---:|---:|
| prefill | 3180 | 4770 | **1841–1909**（0.60× Strata） |
| decode 数学 | 146 | 219 | **121–125**（0.83× Strata） |
| decode 代码 | — | — | 83.7 |

下一刀必须打 **verify MoE 的 4.5 GB 权重读取**（64 expert × 1.74 MB × 40）
或 **prefill 的 QSA/GDN/HC 计算面**；继续加节点融合对 verify 的
23 ms 帮助有限。

## 11. verify 小 M F32 GEMV（2026-12-05）

nsys 显示 verify 第二大项是 `owl_matmul_nt_f32`（router + shared_gate，
80 发 / 6.8 ms）。旧快路只覆盖 m=1；spec verify 是 m=8，走通用 f32
matmul（一线程一输出）。

改法：`owl_matmul_nt_f32` 的 warp/输出快路扩到 **m<=8**，网格
`(ceil(n/8), m)`，`blockIdx.y = token`；每 lane float4 读 16B + warp
shuffle 归约。

效果（4080 AWQ graph + DFlash2 d7）：

| | 改前 | 改后 |
|---|---:|---:|
| spec.verify | 31.5–32 ms | **27.3 ms** |
| spec.round | 36–38 ms | **30.8 ms** |
| 数学 decode | 120.5–125.9 | **132.7 tok/s** |
| 代码 decode | 99.5 | **103.8 tok/s** |

剩余最大项仍是 `owl_moe_expert_gemm_w4a16_f16`（verify ~23 ms）。

## 8. 单 3090 驻留比实测（2026-12-12）

`[store.moe] residency` / `device_slots` 均已接线；K<E 时建 pinned host
store，按 STRP 热度档 seed 前 K 槽，miss 由设备端搬页。单 3090 Ti 41:00
（DFlash2 d4 / graph=true / 65k / chunk4096 / 热度档）实测：

| K | 8k prefill | 8k decode | 32k prefill | 32k decode |
|---:|---:|---:|---:|---:|
| 192 | 3643 t/s | 79.3 | 3260 t/s | 63.6 |
| **224** | **3901 t/s** | **84.2** | **3412 t/s** | **72.6** |
| 240 | 3973 t/s | 67.9 | 3452 t/s | 57.8 |
| K=E | 4705 t/s（chunk 2048） | 163 | —（65k 需 chunk 1024） | — |

K=224 是 24G 单卡 65k 的甜点；chunk 6144 无增益，8192 被 3.0 GiB 瞬态
顶穿。空闲槽改嫁漏清 `res_slot[old]` 的真 bug 已修，并加
`plan_multi_wave_clears_free_slot_residency` 门。2026-12-12 深夜复核：
K=224 在 65k 短/长 prompt 均输出正常；**`ring_slots>0` 的 global staging
在 `max_context>65536` 时会脏 paged 输出**，262K 档必须 `ring_slots=0`
（K=224/R=0 实测 260k prompt 完成、200k 标记召回通过）。定位与下一步见
`packages/owl-worktrees/roadmap.local/2026-12-12-ring-prefill-接线-交接.md`。
