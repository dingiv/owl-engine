# Qwen4 Paged Experts 设计（PagedExpert）

> 版本 v0（2026-12-05）。分支 `feat/qwen4-paged-experts`（基线 = `feat/qwen4-35b-a3b`
> 工作区快照，含 QSA paged / PLE P4 / MoE 全链）。
>
> **一句话**：expert 权重全量常驻在 **pinned host**（UVA 可读），显存只留
> **每层 K 个 expert 槽**；每一层按本步路由在**设备上**做 LRU 落户 + H2D 搬页，
> 再跑既有的 grouped FP8 GEMM。输出与全驻留版**逐位一致**，图捕获面不引入
> host 同步。

参考实现：

- **sglang** `python/sglang/srt/layers/moe/paged_experts/`（`--enable-paged-experts`）
  与 `docs/docs/advanced_features/paged_experts.mdx`：K 槽表 + pinned host store、
  waves、captured decode 的设备端 LRU + page-in、prefill 的 host 波次与合并。
- **Strata**（`repos/Strata`）`src/core/expert_cache.cpp`、`expert_source.cpp`：
  VRAM resident tier 的 slot 表 + residency table、profile 排名、adaptive swap、
  per-layer admission、router lookahead。
- 本项目 `docs/arch/qwen4-35b-a3b-core-design.md` §5.2 / §6.3（早已预留
  "pre 图 → host expert cache → post 图"的切分意图）。

---

## 1. 目标与非目标

### 目标

1. Qwen4-35B-A3B 的 routed experts（FP8 或 W4A8）**不再要求全量驻显存**：
   显存占用 = `K × 每 expert 字节 × MoE 层数`，K 可配。
2. 首版目标硬件 = **2×3090 Ti（FP8）**：把 19.1 GiB/rank 的专家压到
   3.8 GiB/rank（K=64），腾出的显存给长上下文 KV。
3. 第二目标 = **2×3080 20G（W4A8 INT4）**：K=64 时 1.9 GiB/rank，
   使 40 GB 双卡首次可跑 35B-A3B。
4. 正确性判据：**paged 与 unpaged 逐位一致**（同 seed、同 prompt、greedy）。
5. 性能判据：decode 不退到 0.5× 以下；prefill 用大 chunk 摊薄搬页。

### 非目标（v0）

- CPU expert 计算（不把 GEMM 放 CPU；Strata 的 CPU 池不引入）。
- 磁盘 tier（host 装不下才需要；本机 108 GB RAM 足够）。
- expert-parallel / all-to-all。
- expert profile 文件与离线排名（先在线 LRU，profile 留接口）。

---

## 2. 事实与预算（Qwen4-35B-A3B，本地 FP8）

```text
层数 40（全 MoE）；E=256，top_k=8，hidden=2048，inter=512（TP2 本地 256）
per-expert（TP2 本地，FP8）：gate/up [256,2048] + down [2048,256]
                            = 3 × 512 KiB = 1.5 MiB + 3 × 128 B scales
E × 40 层：15.0 GiB/rank（host store）
K=64 槽：96 MiB/层 → 3.75 GiB/rank（显存）
K=128 槽：7.5 GiB/rank
```

- host store 两 rank 各一份（分片不同）⇒ pinned **30 GiB**（FP8）/ 15 GiB（INT4）。
  本机 99 GiB available，可行；PLE 表（20.5 GiB）另计，二者不同时上线。
- 313 GB/s 级 host 带宽不是瓶颈；瓶颈是 PCIe H2D（实测 ~25 GB/s/卡）。

**搬页量估算（decode，单 token，K=64，命中率 h）**

```text
misses/token = 8 × (1-h) × 40 层
bytes/token  = misses × 1.5 MiB（每 rank）
h=0.5 → 240 MiB/token → ~10 ms @25GB/s（过重）
h=0.7 → 144 MiB/token → ~6 ms
h=0.85 → 72 MiB/token → ~3 ms
```

⇒ decode 可用性取决于命中率；K=64/128 + LRU 是 v0 的调参面，后续再加
router lookahead（Strata CS-T / sglang pre-copy）把 miss 提前。

**prefill**：一个 chunk 基本路由到全部 E ⇒ 每层搬 E 个 expert =
15.0 GiB/rank/chunk。因此 paged 档的 `prefill_chunk` 取 **2048**（而非 128），
一次搬页摊到 2048 token；再小的 chunk 会让 TTFT 线性恶化。

---

## 3. 核心模型

```text
host store（pinned, UVA）                device
┌──────────────────────────┐        ┌──────────────────────────┐
│ layer L: E × 6 段         │        │ layer L: K × 6 段         │
│  gate/up/down F8          │  H2D   │  gate/up/down F8（槽）    │
│  gate/up/down scale F32   │ ─────► │  scales（槽）             │
└──────────────────────────┘  copy  └──────────────────────────┘
                                            ▲
  router ids ──► plan 核（设备端）───────────┘
                 │  写 expert_slot[E] / expert_wave[E] / plan[]
                 ▼
        slot_ids 核（每波）→ offsets → dispatch → gather
                 → grouped GEMM(K 槽) → unpermute → 全部波次后 combine
```

### 3.1 三个不变量

1. **槽表是唯一事实**：`expert_slot[e] ∈ [0,K) ∪ {-1}`；`-1` = 不在显存。
   任何 entry 的 expert 若 `expert_slot[e] == -1`，本步必须先被 plan 核落户。
2. **波次不重叠**：一个 entry 只属于一个波；`combine` 按 entry 原序一次求和，
   **不做跨波部分和**（保证与全驻留版逐位一致）。
3. **无 host 回读**：plan / 落户 / 搬页 / 掩码全在设备上；host 只在装载期
   写 host store 与初始槽，运行期只在步末读 logits（既有行为）。

### 3.2 槽布局

槽 bank 与现有 `ExpertBank` 同构，只是 E → K：

```text
gate       [K·I_local, H]  F8E4M3
gate_scale [K·I_local/128, H/128] F32
up / up_scale   同 gate
down       [K·H, I_local]  F8E4M3
down_scale [K·H/128, I_local/128] F32
```

grouped 核（`owl_moe_expert_gemm_f8w_f16` / `..._gemv...`）**零改动**：
把 `e` 传 K、`off` 传本波的 K+1 前缀和即可。

### 3.3 状态（每层，设备）

```text
expert_slot   [E] i32     // -1 或槽号
expert_wave   [E] i32     // 本步该 expert 属于第几波（-1 = 未路由）
slot_expert   [K] i32     // 反查（诊断/驱逐用）
slot_lastuse  [K] u32     // LRU 时间戳（步号）
step          [1] u32     // 每层自增（或全局步号注入）
plan          [2K] i32    // (expert, slot) 对
plan_count    [1] i32
```

### 3.4 波次（静态形状）

- **decode**：要求 `tokens × top_k ≤ K`（准入；`tokens` = 本步行数）。
  ⇒ 恰好 1 波，DAG 里只建 1 组核。
- **prefill**：`W = ceil(E / K)` 波（静态）。每波都建（空波 = plan_count 0，
  copy/gemm 早退），保证 DAG 形状与数据无关。

plan 核的落户策略：

- 单波（`need ≤ K`）：命中者保留原槽并刷新 `lastuse`；未命中者按 `lastuse`
  升序占用**未被本步命中者使用**的槽；被驱逐者的 `expert_slot` 置 -1。
  `expert_slot[e]` 是所有命中者的槽号，`expert_wave[e]=0`。
- 多波（`need > K`）：按 `(resident 优先, 槽号升序, 再 id 升序)` 排序，
  第 r 波 = 第 `[rK,(r+1)K)` 名，槽号 = 名次 % K；每个 expert 都搬
  （无跨波命中）。步末槽表 = **最后一波**的映射，其余 `expert_slot = -1`。

排序/枚举全部按 `e` 升序 + 名次稳定 ⇒ 确定性。

---

## 4. 每层执行流

```text
routed_forward_paged(spec, x, router, paged, wave_count):
  x16 = cast
  logits = x16 · routerᵀ           # [T,E] F32
  route  = softmax → top-k → renorm  # 平面 [2, T·K]（既有核）
  plan(ids, wave_count)              # 设备端：槽表 + 波表 + plan
  seed_copies(plan)                  # H2D：host → 槽（每波一次）
  merged = zeros [T·K, H] F16
  for r in 0..wave_count:
     ids_r, w_r = slot_ids(ids, weights, r)    # 非本波 → K / 0
     off_r      = offsets(ids_r, K, n)
     disp_r     = dispatch(ids_r, w_r, off_r, K, n, k)   # 先 memset 0
     xe         = masked_gather(x16, disp_r.token, disp_r.weight)
     gate/up    = grouped GEMM(bank_slot, off_r, e=K)
     act        = silu(gate)·up
     ye         = grouped down（带 TP allreduce 标记）
     merged     = unpermute(ye, disp_r, merged)          # 只写本波 entry
  out = combine_entries(merged, weights, T, K, H)       # slot 0..K-1 固定序
  + shared expert（既有路径）
```

与既有 `routed_forward` 的差异：

1. `route` 之后多一次 plan + copy；
2. `dispatch` 的 expert 域 = 槽号（K），不是 E；
3. `combine` 改为 entry 序（`merged`），**一次**求和；
4. 其余核（offsets / dispatch / GEMM / silu·mul / TP allreduce）复用。

`combine_entries` 的加法顺序 = `j=0..K-1` 的 entry 序，与全驻留
`combine`（按同一 `disp` 的 slot 序）**逐位一致**；`merged` 的每个 entry
是同一个 expert 对同一 token 的同一 GEMM 结果 ⇒ 逐位一致成立。

### 4.1 为什么不需要 host 同步

- plan 的输入（ids）与状态都在设备；输出（槽表/plan/搬页）都在设备；
- 搬页核直接读 pinned host（UVA），不需要 host 参与；
- 波数是**建图期常量**（decode 1 / prefill `ceil(E/K)`），不是运行期值。

⇒ 与 owl 现有"整模一张 DAG"的执行模型兼容，也能被图捕获
（`Htod`/host 读一个都不进图）。

### 4.2 图捕获

- plan / copy 核无 host 工作、无动态 grid ⇒ 可捕获；
- 每层 `step` 计数与 `lastuse` 在设备上自增（图 replay 不加 host 负担）；
- v0 先 `graph = false` 验证；图档作为 P4 验收。

---

## 5. 装载

### 5.1 host store（装载期一次）

对每层 L、每个 bank 键（6 个），用既有 `Qwen4BankSource::copy_native_into`
（它已处理 TP 分片：gate/up 切行、down 切列）**直写** pinned host 块：

```text
host_alloc(bytes) → Bytes（UVA, owner 在 rank 本地）
copy_native_into(bank_key, 0, part_len*E, host_slice)
```

- 不经设备暂存 ⇒ 装载峰值 = 一个 shard 的页缓存，不是 15 GiB 显存。
- host store 与 checkpoint 布局一致（F8 原字节；scale F32 原字节），
  不做任何重排。
- TP2 两 rank 各建各的分片（同一台机，pinned 合计 30 GiB）。

### 5.2 初始槽

boot 时把每层 `e = 0..K` 的 expert 从 host 搬到槽（与 sglang 的
"slots start holding experts 0..K-1" 同），并写 `expert_slot[e]=e`。
之后由 plan 核演进。

### 5.3 与 loader 的边界

- paged 档 `SparseMoe` **不再声明 E-bank 权重**（`layout()` 不产 bank wants），
  避免 19 GiB 设备装载；
- 槽 bank 与状态由 engine 的 `StatePool` 侧分配（与 `QsaBank`/`PleStateBank`
  同律：固定小账，不进 prefix 快照）；
- `ForwardCtx` 增加 `paged: Option<&PagedExpertLayer>`，模型只读。

---

## 6. 内存账

| 项 | 3090 FP8 K=64 | 3080 INT4 K=64 |
|---|---:|---:|
| host store（pinned, 两 rank 合计） | 30 GiB | 15 GiB |
| 显存槽 bank（每 rank） | 3.75 GiB | 1.88 GiB |
| 状态（40 层 × (E+K+…) × 4B） | ~0.4 MiB | 同 |
| dense/embed/lm_head（不变） | ~5.6 GiB | ~5.6 GiB |
| KV/workspace | 余量 | 余量 |

> 槽 bank 必须进 store 的预算/对账（v0 先由 `StatePool` 固定小账 +
> boot 日志报数；P3 再决定是否进 `PoolLayout`）。

---

## 7. 分期与验收

### P0 机制门（本分支第一步）

- [ ] plan 核：单波 LRU（命中保留 / 未命中占空闲槽 / 驱逐清表）；
- [ ] plan 核：多波（resident 优先 + 稳定排序 + 末波槽表）；
- [ ] copy 核：6 段 host → 槽（F8/F32，16B 对齐；无越界）；
- [ ] slot_ids / masked_gather / unpermute / combine_entries 四小核；
- [ ] **tiny 几何逐位门**：E=8、K=2、H=256、I=128，随机权重 + 随机路由，
      paged 多波 vs 全驻留 `routed_forward` **bit-identical**；
- [ ] 单波命中门：同一路由连跑 3 步，第 2/3 步 `plan_count == 0`。

### P1 模型接线（FP8 / 2×3090）

- [ ] `PagedExpertLayer` 注入 `ForwardCtx`；`SparseMoe` 双形态（Full/Paged）；
- [ ] engine boot：host store 构建 + 槽分配 + seed；日志报 K / 字节；
- [ ] profile `qwen4-35b-a3b-paged-3090-tp2`（8136，chunk 2048，graph off）；
- [ ] 真权重门：同一 prompt，paged vs 全驻留 greedy **逐位一致**（短上下文）；
- [ ] 命中率/搬页量/耗时插桩（每层 plan_count 汇总，步末一次 D2H）。

### P2 性能与扩展

- [ ] prefill 大 chunk + 每层搬页摊薄实测；
- [ ] K 扫描（32/64/128/256）+ 命中率曲线；
- [ ] 3080 INT4（AWQ 产物已在 `models/Qwen/Qwen4-35B-A3B-AWQ-INT4`）；
- [ ] router lookahead / pre-copy（Strata CS-T、sglang pre-copy）把 miss 移出关键路径；
- [ ] 图捕获（decode 单波）。

### P3 收口

- [ ] 文档（本卷 + devlog 实测）；
- [ ] 与 Qwen4 profile/默认档的取舍（paged vs 全驻留：显存换速度）。

---

## 8. 风险

1. **命中率不足**：K=64 时 decode 搬页可能吃掉 20~40% 时间。缓解：K↑、
   lookahead、prefill/ decode 分离的槽策略。
2. **prefill 搬页量 = 全模型**：每 chunk 15 GiB/rank。缓解：chunk ≥ 2048、
   单 chunk 走完 prompt；长 prompt 的 TTFT 会明显高于全驻留档。
3. **host 带宽/PCIe 争用**：两 rank 同时搬页；实测再定 K。
4. **plan 核的确定性**：排序键必须全序（resident, slot, id），并发 atomic 只
   用于计数（不影响顺序），并写进探针门。
5. **图捕获**：`plan` 核读写设备状态、copy 核读 host UVA —— 需确认
   driver 的捕获路径不把 host 块当"需同步"处理（P0 先 eager，图档另验）。
6. **退出/异常**：host store 是 pinned（不可换出），boot 失败必须释放；
   沿用 `host_alloc/host_release` 的 owner/attach 纪律。

---

## 9. 与现有代码的接口（v0 草案）

```text
crates/models/src/layers/moe/paged.rs   PagedExpertLayer<'a> / paged_forward()
crates/models/src/layers/moe.rs         FeedForward::SparseMoe 增加 paged 分支
crates/models/src/module.rs             ForwardCtx.paged
crates/kernels/cu/elems/moe_paged.cu    plan / copy / slot_ids / gather / unpermute
crates/kernels/src/ops/elems.rs         5 个新 KernelPick
crates/kernels/src/driver.rs            5 个 Entry
crates/engine/src/mem/expert_store.rs   host store（pinned + copy_native_into）
crates/engine/src/mem/expert_pool.rs    slot bank + 状态 + seed
crates/engine/src/exec/…                ctx 注入（每步视图）
crates/shared/src/config                 [store.moe] enabled / device_slots
profiles/qwen4-35b-a3b-paged-3090-tp2.toml
```

---

## 10. 命名

- **PagedExpert**（单数）/ **Paged Experts**（技术名，与 sglang 一致）；
- 代码前缀：`moe_paged_*` / `PagedExpertBank` / `paged_experts_*`；
- 中文文档里不写"分页专家"以外的别名，避免与 QSA/prefix 的"页"混淆。

---

## 11. 落地记录（2026-12-05，本分支）

### 11.1 已实现（P0 + P1 首段）

```text
crates/kernels/cu/elems/moe_paged.cu      6 个核（plan/copy/slot_ids/gather/unpermute/combine）
crates/kernels/src/ops/elems.rs           KernelSpec × 6（tag = dom.elem/role.elem/phase.*）
crates/kernels/src/driver.rs              KernelPick × 6 + 入口分派
crates/models/src/layers/moe/paged.rs     PagedSpec/HostBank/State/Layer/Runtime +
                                          routed_forward_paged（形状决定波数）
crates/models/src/layers/moe.rs           SparseMoe 双形态（Full/Paged）；layout 不声明 E-bank
crates/models/src/module.rs               ForwardCtx.paged（按层注入）
crates/models/src/layers/qwen4.rs         new_with_ple_paged / attach_paged / blockers 门
crates/models/src/formats/qwen4_load.rs   load_qwen4_dir_paged
crates/engine/src/mem/expert_pool.rs      host store 直写 + 槽/状态分配 + seed
crates/engine/src/loader.rs               load_qwen4_paged
crates/backends/iface/{contract,handle}.rs  DeviceClient::host_alloc（GPU 覆写/Handle 直通）
crates/shared/src/config                  [store.moe] enabled / device_slots
profiles/qwen4-35b-a3b-paged-3090-tp2.toml
```

### 11.2 门（全绿）

```text
GPU 逐位（合成权重）：
  E=8/K=2  T=1 单波、T=3 四波        == 全驻留（逐字节）
  同状态第二轮 T=1                  plan_count == 0（LRU 命中）
  E=256/K=8/T=8（32 波）            == 全驻留
  E=256/K=64/T=8（单波、最多 64 miss）× 4 组路由 == 全驻留
  E=256/K=64/T=12、16（2/4 波）     == 全驻留

GPU 逐位（**真权重**，官方 FP8 checkpoint；layer 0/1/20/39 × rank 0/1，
K=8/32/64）：
  全驻留 bank（直接上卡的同源字节） vs paged（host store + 槽）
  ⇒ 逐字节一致（2 组 router/x）

owl-models lib：478 passed / 5 known-red（与基线一致）
```

### 11.3 真机整模（2×3080 20G，官方 FP8，`OWL_QWEN4_PAGED=<K>`）

```text
K=64：vram used ≈ 8.5 GiB/卡（live 16.1 GiB/rank；全驻留档需要 ≈19 GiB/rank）
      prefill + 32 decode ≈ 30 s（引擎 eager 基线本身 ≈0.9 s/token，与 K 无关）
K=8 ：≈30 s（同量级）⇒ 当前瓶颈不是搬页，是 Qwen4 eager 执行面
```

**未决（下一会话第一件事）**：整模首 token 在 `K=8/32` 与 `K=64` 下不同
（`P` vs `!`）；单层真权重门在 0/1/20/39 层 × 两 rank × K=8/32/64 全部
逐位一致 ⇒ MoE 层本身已排除。剩余嫌疑按序：

1. 整模 **K=64 单波**（`entries = T·K = 64 = K`）时解释器块分配/生命周期
   不同，暴露引擎级（非 MoE）调度/复用问题；
2. 需要**全驻留整模 oracle**（2×3090 空闲时跑 `qwen4-35b-a3b-3090-tp2`）
   逐 token 对拍；
3. 若 1 成立：在 `[probe]` 面加块级 trace（`OWL_TRACE_RING`）对比两种 K 的
   发射序/块 id。

### 11.4 已知边界

- PLE 未接（本档 `qwen4_ple=false`）；
- 图捕获未验（profile `graph=false`；核本身无 host 工作）；
- 3080 的 W4A8 档未接（AWQ-INT4 产物存在，需 AWQ bank 源 + W4A8 grouped 核）；
- 无命中率插桩（plan_count 只在测试里读回）；
- host store 构建 ≈ 2 min（30 GiB/两 rank，冷盘），是全驻留档的额外启动成本。

## 12. AWQ-INT4（g32）第二格式（2026-12-05）

### 12.1 格式与语义（逐字节核实）

检查点 `models/Qwen/Qwen4-35B-A3B-AWQ-INT4`（awq-forge 由官方 FP8 档 RTN
g32-asym 产出；dense 主干/embed/lm_head 保持 BF16）：

```text
...experts.E.{gate,up,down}_proj.weight_packed    I32 [out, in/8]
...experts.E.{gate,up,down}_proj.weight_scale     BF16 [out, in/32]
...experts.E.{gate,up,down}_proj.weight_zero_point I32 [out/8, in/32]
```

- **落盘 nibble = 无符号 q**（0..15）。CT `pack_to_int32` 先给 `q-8` 加
  `offset = 8` 再打包 ⇒ 文件里就是 q。用 `unpack_from_int32 + 8` 与逐字节
  解码对拍 **完全一致**（q_byte == q_ref，zp 同）；
- `zero_point` **沿 out 8 行/word**（每 word 8 个 int4，LSB = 行 0）；
  权重沿 in（每 i32 8 个 nibble，LSB = 列 0）；
- 反量化 `W = (q - zp) * scale`（双无符号域）。

实测相对误差 vs FP8 源：`rel_fro = 8.4%`（RTN g32，无 AWQ 激活搜索；见
`quant_report.json`）。

### 12.2 实现

```text
bank 源   Qwen4BankSource 的 Part 增三臂（AwqW/AwqS/AwqZ）：
          part_len 以**源原生元素**为单位（I32 字 / BF16）；权重 U8 nibble
          视图 = rows×cols/2 字节。TP 窗口沿用 gate/up 切 out 行、down 切
          in 列（down 的 CTA 列窗 = I_local/8 字）。
host/槽   engine::mem::expert_pool::build_awq：九段（权/scale/zp × 三投影），
          每 expert：权 3×I·H/2 B、scale 3×(I·H/32×2) B、zp 3×((I/8)·(H/32)×4) B。
          单 rank（TP2，I_local=256/H=2048）≈ **9.1 GiB**（K=256 全驻留）。
GEMM      owl_moe_expert_gemm_w4a16_f16（新核）：与 FP8 grouped 核同构，
          grid=(ceil(rows/128), E)，B 侧 nibble 双缓冲 + [2][BN] scale/zp
          **也按 stage 双缓冲**（见坑 2）；A 侧 F16（W4A16；int8 激活留给
          后续 W4A8 臂）。
GEMV      owl_moe_expert_gemv_w4a16_f16（decode）：一 warp 一行、16B/lane
          = 32 nibble，`qsplit = clamp(cols/1024,1,4)`；g32 scale/zp 在
          一个 lane chunk 内恒定。与 GEMM 对拍 max|diff| = 9.8e-4。
copy      九段搬页核 owl_moe_paged_copy_awq（与六段核同语义，段数不同）。
resident  PagedSpec.slots == experts ⇒ **resident 分支**：跳过 plan/copy/
          slot_ids，dispatch 直接按 E 维（与 `routed_forward` 同节点 ⇒ FP8
          档与全驻留逐位一致）。
```

### 12.3 门

```text
合成 AWQ 单层（CPU 真值：逐字节反量化 + f32 matmul）
  E=8/H=256/I=128/T=23 entries：gate max|diff| 5.1e-4；全链 max|diff| 3e-5
AWQ paged 等价：K=E（常驻）vs K=4（2 波搬页）逐字节一致
FP8 回归：paged vs 全驻留逐字节；新增 K=E resident 门（plan_count==0）
owl-models lib：487 passed / 5 known-red（基线不变）
整模：2×3080 20G AWQ K=256 装载 40 s（9.1 GiB/rank host+device），
      生成 4 token 正常退出；VRAM ≈ 13.4 GiB/卡（含 8192 ctx 池）
```

### 12.4 实测（2×3080 20G，K=256 全驻留，release）

| 场景 | 数值 |
|---|---|
| prefill 512 tok（TTFT） | **~562 ms ≈ 913 tok/s** |
| prefill 1024 tok | 1166 ms ≈ 879 tok/s |
| prefill 2048 tok | 2848 ms ≈ 720 tok/s |
| prefill 4096 tok（chunk 1024×4） | ≈ 650 tok/s（旧测 616） |
| decode 64 tok（graph=false） | 8.6–10.6 tok/s |
| decode 64 tok（**graph=true**） | **20.3 / 13.8 / 7.8 tok/s @ ctx 512/1024/2048** |
| MoE 单层微基准（E=256/K=256，release） | T=1 **2.5 ms** / T=512 **4.0 ms** / T=1024 **5.8 ms** |

**归因**（微基准 + 引擎 metrics）：

1. 单 MoE 层 T=1 ≈ 2.5 ms × 40 = **100 ms/token**；引擎 decode.step
   实测 ≈ 122–166 ms/token。**GEMV 落地后 T=1 层时 2.57 → 2.57 ms 不变**
   （单 gate 节点 0.41 ms，纯 elementwise 节点 0.065 ms）⇒ decode 的主项
   不是 MoE 权重带宽，而是**每层 ~20 个节点的 eager 税 + 小核**；
   下一步 = token graph（整步捕获），不是继续换 GEMM 形态。
2. prefill 侧 MoE 只占 ~20%（T=1024 5.8 ms×40 ≈ 232 ms / 1041 ms）；
   其余是 attention/GDN/HC/shared-expert + eager 节点税 ⇒ 下一步的
   token graph 与 W4A16 GEMV 分别对 prefill/decode 更有效。
3. Strata 同卡 prefill 3180 tok/s（95% 驻留）仍显著领先；其 token graph
   与 CPU 分算是差距主体，不是 expert 字节。
4. **CUDA Graph 已接**：`feat/qwen4-35b-a3b` 的 `3d88e91d`（QSA/PLE 步表 +
   decode 图槽）本就在本分支基座里；profile 置 `graph=true` 后 decode
   **2×**（512 ctx 10.6→20.3 t/s），且不再降级 eager。图回放后 decode 随 ctx
   下降（20.3→7.8）⇒ 余下瓶颈是 QSA/GDN 注意力核，不是 host/MoE。
5. **HC block_inject 修复（e8200a27）后输出恢复连贯**（`" important; it is"`）；
   此前的 `P-FK / AX第.com` 乱码根因是 HC 接线错位，不是 PLE 缺失。

### 12.4.1 配置域（2026-12-05）

expert/PLE 的分层不再挂在 `[model]` 上，统一进 `[store]` 子域：

```toml
[store.moe]
enabled = true          # 原 [model] paged_experts
device_slots = 256      # 原 [model] paged_experts_slots（1..=1024）
host = "pinned"         # 当前唯一实现；mmap/off 未接线 ⇒ 拒启
disk_dir = ""           # 非空 = 磁盘层，未接线 ⇒ 拒启
evict = "lru"           # lru | lfu（频率+近期；hits 每 1024 步减半）

[store.ple]
table = "pinned"        # pinned | mmap（检查点 shard 只读映射 + host gather）
disk_dir = ""           # 非空 = 受管磁盘层，未接线 ⇒ 拒启
```

未接线的档位**在配置校验期响亮拒**（不静默降级）；`enabled=false` 时给
`device_slots` 也拒（不静默忽略）。

### 12.6 PLE(n-gram) 表的 mmap 档（2026-12-05）

```text
[store.ple] table = "mmap"
  ├─ 打开：128 个 shard 的只读 mmap（不复制、不 pin、不 host_alloc）
  ├─ 查表：host gather（T×heads 行 × dim F8 → e4m3×scale → f16）
  │        → htod 进已有的 ple_emb 图槽（T=1024 时 4 MiB）
  └─ 页：内核 page cache 管，可被回收（pinned 段不可换出）
```

- **门**（真机 3080，AWQ 检查点，表 19.07 GiB）：
  - `emb_matches_checkpoint_if_env`：48 行 × 128 维与检查点**逐位一致**
    （pinned 与 mmap 两档都过）；
  - 整模 PLE on：pinned/mmap 都出连贯文本；mmap 指纹两次 boot 一致；
  - `PleMmapTable` 单元门：合成 2 shard × F8 → gather == 逐字节解码。
- **装载**：mmap open 2.0 s（pinned 21.9 s，省掉 19 GiB pinned 分配 +
  一次全表拷贝）；代价是运行期按需入页。
- **性能**（2×3080 AWQ K=256，graph=true，PLE on）：
  prefill 667/499 t/s @512/1024（PLE off 908/879）；decode 21.2/12.6 t/s
  （PLE off 20.8/13.8）⇒ PLE 的 host gather + conv/gate 约吃 25–35% prefill。
- **未决**：整模 PLE 冒烟文本逐次不同（同档重跑也不同）；`emb` 已逐位
  一致 ⇒ 变量在下游 conv 状态/会话初始化，与 mmap 档无关（另案）。

### 12.7 MoE 路由性能与召回（2026-12-06）

**逐核归因**（`OWL_GPU_PROF=1` + `OWL_AWQ_PROF=1`，E=256/I=256/H=2048，
K=256 常驻，单层，release）：

| 核 | T=1 | T=512 | T=1024 |
|---|---:|---:|---:|
| `owl_matmul_nt_f32`（旧 router） | 0.070 ms | 1.417 ms | **2.824 ms** |
| `owl_router_matmul_nt_f32`（新） | —（T<128 用旧核） | **0.181 ms** | **0.186 ms** |
| `owl_moe_expert_gemm_w4a16_f16` ×3 | 0.214 ms | 1.053 ms | 1.342 ms |
| `owl_moe_paged_gather_f16`（16B 向量化后） | 0.009 | 0.067 | 0.139 |
| `owl_moe_router_f32` | 0.014 | 0.027 | 0.041 |
| `owl_moe_dispatch/offsets/combine/silu` | ≤0.014 各 | ≤0.043 各 | ≤0.068 各 |

⇒ layer 墙钟：T=1024 9.06→**6.44 ms**（GPU 里 router 从 61% 降到 4%）；
T=512 6.16→**4.87 ms**；T=1 不变（tiled 在单 token 空转 62/63，走旧核）。

- 新核：`cu/elems/router_matmul.cu`（64×64×16、4×4 寄存器累加、f32 累加）；
  **与旧核逐位一致**（求和序同为 k 升序；门 `router_fast_matches_matmul_nt`
  在 T=1/5/512/1024 上 Δlogits = 0，top-k 下标逐位相同）。
- 选路：`t >= 128` 才用 tiled（T=1 0.167ms vs 0.070ms），decode/short 走旧核。
- **gather 向量化**（2026-12-06）：一行 = H/8 个 16B 拷贝（H%8==0 且 16B
  对齐时），T=1024 0.226→0.139ms、T=512 0.114→0.067ms；标量尾路保留。
- layer 墙钟再降：T=1024 6.20ms、T=512 4.77ms。

**召回（K<E 档）**：`[store.moe] evict = "lru" | "lfu"`。LFU 在 plan 核里
维护 `hits[E]`（每 1024 步减半老化），受害者 = `(hits 最小, lastuse 最小)`；
LRU 保持旧行为。合成偏斜门（E=32/K=4/top-2，60 步）LRU 65 miss /
**LFU 61 miss**。真实 K=64 档的命中率对比待命中率插桩后做。

### 12.5 坑（AWQ 新增）

1. **nibble 不是 `q-8` 补码**：CT 的 `pack_to_int32` 内部 `+8` 偏移把
   `q-8` 又推回 `q`；按 `nib ^ 8` 解码会全错（综测 2.3 → 0.0005）。
2. **scale/zp 必须按 stage 双缓冲**：下一 tile 的 load 在当前 tile MMA 前
   发出；单缓冲会被同步写覆盖（实测逐位门直接红）。
3. **AWQ 的 `dep` 槽是 U8**：`slot_ids` 的 FP8 声明 F8E4M3 会拒绝 nibble
   块 ⇒ 第二入口 `owl_moe_paged_slot_ids_f32_awq`（同 body，不同声明）。
4. **safetensors 索引曾把 I32 当元数据跳过**：`open_dir_allow_metadata`
   只跳过 I64/BOOL；I32 必须进索引（weight_packed/zp 都是 I32），
   `copy_native_many` 的 dtype 白名单加 I32→U32。
5. **tag filter**：`ModelFormat::Qwen4` 原先不放行 `quant.weight` facet；
   AWQ 核声明 `quant.w4a16` ⇒ 服务器首个请求就被准入拒。Qwen4+W4a8
   必须 push `QUANT_W4A16 + QUANT_AWQ`。
6. **TP AR v1 单槽 32 MiB**：down 输出 = T·top_k·hidden·2B ⇒ **chunk 最大
   1024**（2048 时 64 MiB 被响亮拒）。想跑 4096 需抬 `SLOT_BYTES` 或等
   S5 多块。
7. **配置白名单**：`store.moe.device_slots` 是 `Option` 且跳过序列化 ⇒ 不在
   full schema 里，必须进 `OPTIONAL_SCHEMA_KEYS`。

