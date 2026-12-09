---
name: optimize-cuda
description: owl 引擎的 CUDA 算子优化操作手册:先把测量坑排掉,再把张量/访存/指令三本账折成 cycle 找出唯一主犯,按 18 类瓶颈的判据处置(issue bound、INT32 半速、smem bank、L1/L2/HBM、占用率掉档、屏障、launch/CUDA Graph、波量化…),并列出本仓实测过的**负结果**(warp 特化/软件流水/让寄存器/消 bank 冲突 都曾无效)。在写或改 owl 的 .cu 核、给 driver 选核、拆 nsys/ncu 归因、判断"该改算法还是该换机器"、做 prefill/decode 性能冲刺时用。关键词:CUDA、kernel、算子优化、瓶颈、issue bound、IPC、occupancy 占用率、寄存器 spill、smem bank conflict、L1、L2、HBM、roofline、nsys、ncu、CUPTI、SASS、cp.async、张量核 mma、CUDA Graph、launch cost、波量化、owl_kernels、driver resolve。
---

# optimize-cuda —— 在 owl 里优化一个 CUDA 算子

> **权威读物在 `codes/docs/cuda/`**(不是 owl 包内,是工作区级概念笔记,4 篇约 860 行):
> 1. `瓶颈全景与坑点清单-2026-11-04.md` —— 18 类瓶颈速查 + 35 条坑 + 决策表 + 测量纪律 + 六问
> 2. `issue-bound-与-launch-cost-2026-11-04.md` —— 发射受限判据 / 算子融合三层 / launch cost 与 CUDA Graph
> 3. `寄存器与缓存-怎么玩-2026-11-04.md` —— 寄存器·smem·L1/L2·I-cache 四条预算
> 4. `执行层次-stream-grid-cta-warp-与计算单元-2026-11-04.md` —— 五层执行体 + 单 SM 单元配置 + 术语表
>
> 绝对路径前缀:`/home/div/Documents/codes/docs/cuda/`(从本 skill 目录出发是 `../../../../../docs/cuda/`)。
> 本 skill 只写**操作顺序、判据与负结果**;数字与推导看原文。

### 深读文件(本目录,按需展开)

| 文件 | 什么时候读 |
|---|---|
| `01-toolchain.md` | 先搞清这台机器上 ncu/nsys/CUPTI/SASS/DCGM 各在哪、怎么提权、十条常用命令 |
| `02-ncu.md` | 单核归因:section 选择、六本账怎么读、**PM Sampling 时间轴**、roofline、常用 metrics、坑 |
| `03-nsys-cupti.md` | 整轮时间线、`--cuda-graph-trace=node`、sqlite 查询、nsys+ncu 合成"时间占用图" |
| `04-optimization-techniques.md` | 按瓶颈类别的手段总表(访存/并行/指令/同步/融合/布局/算法) + 本仓负结果库 |
| `05-case-studies.md` | 本仓真实案例(GDN/MoE/HC/marlin/row-warp/QSA/MTP)与工程坑 |
| `06-hardware-limits.md` | 3090Ti/3080/4080 的峰值、roofline 常数、字节账、自己校准的方法 |

**规则:没有判据不动手。** 先 `05` 查同型,再 `04` 选手段,用 `01–03` 取数,用 `06` 算分母。

---

## 0. 什么时候用 / 不用

**用**:某个核/某段前向"明显比预期慢";要判断该改算法、该改指令、还是该换机器;
要做 A/B 但不确定先量什么;要加一个新核并想知道它该长什么样。

**不用**:问题在 host 侧(配置、图捕获、调度、KV 账)。先用 `develop-owl` 的 metrics/`nsys` 确认
wall ≫ Σ kernel 之前,不要进核里。

---

## 1. 十分钟判主犯(顺序不可换)

### 第 1 步:先排测量坑(否则对着噪声调三天)

- **每点 fresh server**;同 server 连跑多个长度会让 KV 池累积/驱逐(本仓实测 64k TTFT 34 s→147 s)。
- **同模式对比**(eager↔eager、graph↔graph);混模式能造出 2.37× 的假收益。
- 锁频 / 同温态复跑,报告写"重复 2 轮一致 ≤0.5%"。
- token 用 `usage.completion_tokens`,不数 SSE chunk;固定 `output-length` + `ignore_eos`。
- 测 prefill 关 `prefix_cache` 或每轮换 nonce;首跑暖机 1~2 次再计时(JIT/页错误/磁盘冷)。
- 计时只包 GPU 段,event 与目标工作**同流**。
- 钉卡用 UUID/BDF,`CUDA_DEVICE_ORDER=PCI_BUS_ID`(进程内 CUDA 序 ≠ nvidia-smi 序)。

完整 12 条见原文 §2.A。

### 第 2 步:三本账折成 cycle,找出**唯一**主犯

| 账 | 位置 | 判据 | 解药 |
|---|---|---|---|
| **指令/发射**(issue bound) | SM 内循环体 | IPC ≈ 4(或"砍指令 ⇒ 时间等比降") | 减每份数据的指令数;让指令便宜(立即数/UR/宽访存) |
| **张量管** | SM 的 mma 发射口 | mma 时间 / 总时间 ≥ ~90% | 更快 dtype(s8≈2× f16)/换格式/降冗余 mma |
| **访存** | L1/L2/HBM | `dram__bytes` 打满 或工作集压进 L2 后明显变快 | 降精度、扩复用、重排遍历、`.cg` 绕过 L1 |

三条纪律:**占比要能相加成 100%**;**消除法 > 分析**(分析出 8-way bank 冲突、实测主犯是
指令数 —— 以实测为准);**先排测量坑**。

### 第 3 步:消除法 / 加料法

- **消除法**:把疑似热点的那段循环删掉(结果不必正确),看时间掉多少 ⇒ 得到上界。
- **加料法**:再加一条同类指令(如多一条 mma、多一次 `ex2`),时间等比涨 ⇒ 确认是它。
- 占用率先算一遍,掉档的话一切优化都白搭:
  `每 SM CTA 数 = min(65536/(regs·32·warps), 100KB/smem, 64/warps)`
  (寄存器以 **256 个/warp** 为粒度分配,每线程上限 255)。

---

## 2. 十八类瓶颈速查(判据 → 处置 → 本仓例证)

| # | 瓶颈 | 判据 | 处置 | 本仓例证 |
|---|---|---|---|---|
| 1 | 发射受限 | IPC→4;砍指令等比降 | 减指令 / 让指令便宜 | P8 预填 **3.76/4 IPC** |
| 2 | 张量管受限 | mma 占比 ≥90% | 换 dtype/格式 | P8 仅 **~50%** ⇒ 不是它 |
| 3 | FP32 管受限 | FFMA 密度极高 | 折算式/换 dtype | epilogue 54% 未打满 |
| 4 | **INT32 半速** | IMAD/LOP3/SHF 占比高(本机 INT32 只有 FP32 一半,换卡先重查) | 地址 32 位化、swizzle 化简、立即数 | P8 寻址 16% |
| 5 | SFU 受限 | MUFU(exp2/rcp/rsqrt)密集 | 近似式/合并归约 | softmax 每块 16 条 `ex2` |
| 6 | smem 带宽/bank | `LDS/STS/LDSM` 多;**消掉冲突后变快**才算 | swizzle/padding/宽访存 | 分析 4-8 way,**实测主犯是指令** |
| 7 | L1 容量 | 工作集 > carve-out 后变慢 | 缩 tile、`.cg` 绕过 | `cp.async.cg` = 绕过 L1 |
| 8 | L2 容量 | 压进 L2 后明显变快 | 提复用/时序对齐 | 压到 L2 只赚 **5.4%** ⇒ 不是墙 |
| 9 | HBM 带宽 | 同上但幅度大 | 降精度/扩复用 | 同 #8 |
| 10 | 延迟受限 | IPC 低(1~2)+ 占用率低 + 依赖链长 | 提占用率/软件流水/拆依赖 | 早期 QK mma→epilogue |
| 11 | 占用率/资源 | `min(65536/(regs·32·w),100KB/smem)` 掉档 | 减 regs/smem、`__launch_bounds__` 试算 | 255 regs ⇒ **恰卡 2 CTA** |
| 12 | 屏障 | 屏障前后空转 | 双缓冲、合并阶段、挪屏障位置 | 每块 2 次屏障(K 单缓冲的代价) |
| 13 | launch/CPU | nsys 有 kernel 间空隙;wall ≫ Σkernel(每次 launch ≈3~10 µs) | CUDA Graph / baked plan / 批处理 | decode 每步几百小核 ⇒ `fi_cuda_graph` |
| 14 | I-cache | 指令没少但变慢;循环体巨大 | 控 unroll、冷路径移出 | 循环体 **~24 KB SASS** |
| 15 | 波量化/尾效应 | CTA 数 ∤ (SM×CTA/SM) | 细化工作量/动态平衡 | 768 CTA/168 槽无尾损 |
| 16 | 发散串行化 | 分支两侧都长且 lane 分裂 | 谓词化(FSEL)、重排 | 条件装载改 FSEL **+3%** |
| 17 | HBM 分区踩踏 | 2 的幂 stride 下带宽骤降 | 改 stride/加扰动 | 未遇 |
| 18 | atomic/全局争用 | 同地址高并发 | 分片归约、warp 内先聚合 | 未用 |

---

## 3. 症状 → 层次(一页决策)

| 你看到的 | 先查 | 再查 |
|---|---|---|
| wall ≫ Σ kernel,nsys 有空隙 | launch/CPU(#13) | 流是否隐式串行 |
| 单核 IPC ≈ 4,砍指令就快 | 发射(#1) | 减指令三招 |
| 单核 IPC 很低 | 延迟(#10) | 占用率(#11) → 带宽(#6~#9) |
| 加一条 mma 就变慢 | 张量管(#2) | 换 dtype/格式 |
| 地址/位操作占比高 | INT32(#4) | 32 位偏移/uniform |
| **消掉 bank 冲突却没变快** | **回看 #1** | 指令数才是主犯(本仓教训) |
| 偶发错/NaN | 竞态(§2.B) | 溢出(int32 / f16 acc) |
| 换进程/换卡就变 | 测量坑 | 钉卡/锁频 |

---

## 4. 先别试:六个"看着像解药"的负结果(本仓实测;换卡先复测)

| 手法 | 为什么不行 |
|---|---|
| warp specialization(生产/消费分组) | 指令总数不变,只治延迟;同 SM 两组相位锁死 ⇒ **+36% 慢** |
| 软件流水 / 双缓冲 | 同上,实测在噪声内 |
| 让出寄存器 / 消 spill | 寄存器不是瓶颈:f16 acc 让出 64 reg 反而 **+3.9%** |
| 换 dtype(f16 累加器) | 抵消收益的是**指令数上升**(转换不向量化) |
| 提高 occupancy(指令数不变时) | 对 issue bound 无益,还可能挤出 CTA |
| 加 staging smem "提复用" | CTA/SM 从 2 掉到 1,损失远大于省下的全局读 |

**另一个反直觉**:`分支相位共享同一份寄存器预算` —— warp 特化的两组状态在回边取并集,溢出更重。

---

## 5. 按执行层次排障

| 层 | 先看什么 |
|---|---|
| Stream | 是否 legacy default stream(隐式串行);跨流没有时序保证 ⇒ 必须 `event` + `StreamWaitEvent`;图捕获期间不许 host 工作 |
| Grid | CTA 数是否 ∤ 槽位(尾波);块大小是否超 `maxThreadsPerBlock` |
| CTA | smem 是否 >48 KB(要 `cudaFuncSetAttribute` opt-in);`__syncthreads` 是否在分歧分支里;覆盖别人还在读的 smem 前有没有屏障 |
| Warp | `__shfl_sync` 前是否收敛(`__syncwarp`);发散是否该谓词化;`ldmatrix` 行地址 16 B 对齐 |
| Thread | regs/thread ≤255、spill(`STACK/LDL/STL`)、局部数组被取地址 ⇒ 掉 local;`size_t` 地址 = 两条 IMAD |

工具:`cuobjdump -res-usage`、`nvdisasm`(看 `.reuse`/UR/立即数/LDSM 偏移)、
`compute-sanitizer --tool memcheck|racecheck`、`nsys`(时间线先判 launch/空隙)、
`ncu_cli`(本机已装:免密 root 采计数器,例:`ncu_cli --set full -o /tmp/x.ncu-rep ./app`)。

---

## 6. owl 里的落点

**代码**:设备码源头 `crates/kernels/cu/<域>/*.cu`;登记在 `crates/kernels/src/ops/<域>.rs`
(`KernelSpec` + `SOURCE = include_str!`);选核在 `crates/kernels/src/driver.rs`
(按几何/dtype/优先级挑臂);**新增/换算子先读** `packages/owl/docs/devlog/kernels/kernel-admission.md`
与 `operator-contract.md`(准入、tag、双面 client/server、`LaunchMsg` 不暴露流)。

**构建**:按目标卡选 feature(`arch-sm75/86/89/120`,可 fatbin 多代);AOT cubin 由 `build.rs` 编
`$OUT_DIR/cubins`,按**源文本哈希**查表;选臂读 `OpEnv.hw.arch`,别用编译 feature 猜运行期。
⚠️ 增量闸只看 `.cu`:**改了 `.cuh` 记得确认它进了指纹/`rerun-if-changed`**,否则"没生效"。

**测量**:`OWL_GPU_PROF=1`(逐核账)+ `owl_shared::metrics`(timer/counter,严格配对);
端到端用 `packages/llm_speedtest`(统一尺,`--flavor std` 五点三轮);口径纪律见
`docs/devlog/dev/profiling.md`。

**门**:`#[owl_test]`;GPU 套件必须 `--test-threads=1`;跑前轮询空卡(`<500 MiB`);
恒等/真值门一律 spec-off;投机改动要 greedy spec ≡ no-spec 逐位一致。

---

## 7. 上船前六问(改完再提交)

1. 这刀**变指令数**了吗?(issue-bound 核上不变就别指望收益)
2. 变**每 SM 的 CTA 数**了吗?(regs/smem 任一越档先算预算)
3. 变**数值**了吗?(dtype/尺度粒度 ⇒ 必须过质量门;地址/布局改动通常不变)
4. **同步位置**对吗?(覆盖 smem 前有屏障;分歧分支里没有屏障)
5. **对齐/越界**对吗?(`ldmatrix`/`cp.async` 16 B;尾部行)
6. **测量干净**吗?(fresh 进程、同模式、锁频、usage 真值)

验收写法:同窗口 A/B、重复两轮差异 ≤0.5%、e2e 用统一尺、给出"改了什么账"的一句话。

---

## 8. 参考

- 上一节所列 4 篇 `codes/docs/cuda/`(权威)
- `packages/owl/docs/devlog/kernels/int8-prefill-opt-community-2026-11-04.md` —— P8 预填核六轮实测(消融/负结果/指令账/SASS 审计),**最好的样板战例**
- 换卡/换代际时:`packages/owl/docs/bench/fp8-sm89-native-mma-2026-11-04.md`、`packages/owl/docs/devlog/kernels/sm120-fp4-mma-facts.md`
- `packages/owl/docs/devlog/kernels/kernel-admission.md` / `operator-contract.md` —— 加核与契约
- `packages/owl/docs/devlog/dev/profiling.md` —— 口径与工具
- `packages/owl/docs/devlog/perf/pitfalls-cuda.md` —— CUDA/Graph 判例台账
- `packages/owl/docs/devlog/perf/optimization-candidates.md` —— 当前性能工作清单
- 姊妹 skill:`develop-owl`(代码形状与仓库纪律)
