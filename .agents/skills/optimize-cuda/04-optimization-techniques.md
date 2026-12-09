# 04 · CUDA 优化手段总表（按瓶颈分类，带判据）

> 用法：先用 ncu 判出瓶颈类别，再在下表找对应手段。**每条都先问"判据是什么"**，
> 没有判据的改动一律不做。末尾是本仓实测过的负结果，动手前先对照。

## 0. 决策树（30 秒版）

```
核慢
├─ wall ≫ Σkernel? ──是──> host/图/同步（04 §5、03）
└─ 否
   ├─ waves < 1 或 CTA 数 < SM? ──是──> 加并行/合并 launch（§2.3）
   ├─ 占用 < 25% 且 stall=long_scoreboard? ──是──> 访存延迟/形状（§2）
   ├─ DRAM% > 75%? ──是──> 带宽墙：减字节/换布局/去重复读（§1、§6）
   ├─ SM% > 80%? ──是──> 算力墙：减指令/换张量核/降精度（§4）
   ├─ smem scoreboard / barrier > 30%? ──是──> 消屏障/换手/加 ILP（§2.4、§4.4）
   └─ 都不是? ──> 回到测量（可能账算错了）
```

## 1. 访存类

| 手段 | 判据 | 做法 | 风险 |
|---|---|---|---|
| 合并访问 | 一条 warp 指令打多个 sector；`MemoryWorkloadAnalysis` sector 命中低 | 线程按连续地址取；行内 32B 对齐 | 布局契约可能不让动 ⇒ 核内 smem 换手 |
| 向量化 | 标量 2B/4B 访问多 | `float4/uint4`、`ld.global.v4`、16B 对齐 | 尾部/非对齐要退回标量 |
| `__ldg` / 只读缓存 | 读多写少且 L1 命中低 | 只读指针 + `__ldg` 或 `const __restrict__` | 对写路径无效 |
| smem 换手 | 跨距访问（如 `[k][v]` 布局写回） | 装载按 (row,span) 32B → smem → 计算按 lane 取 | 加 barrier；早退必须全 CTA 一致 |
| 双缓冲 / `cp.async` | 计算与装载不能重叠；stall=long_scoreboard | Ampere 用 `cp.async` + 两级 buffer | smem 翻倍；注意 commit/wait 组 |
| 减少重复读 | 同一权重被多个 entry 重复读 | 按专家/矩阵分组（dedup），一次读全行 | 需要索引/直方图，控制面变贵 |
| 读写分离 | 写回是凶手（读 2MB+写 2MB，写占 60%） | 能不写就不写（verify 不提交状态）、写合并、f16 存储 | 语义/精度必须显式验证 |
| L2 persistence | 权重反复被多核读、L2 命中低 | `cudaStreamSetAttribute` access policy window | 大权重超 L2 无效；图捕获下要小心 |
| 对齐/整 sector | 2B 写、跨 line 写 | 行内 32B/128B 对齐、4B 合并 | 改布局影响面大 |

## 2. 并行度 / 延迟类

| 手段 | 判据 | 做法 | 风险 |
|---|---|---|---|
| 加 CTA / 改 tile | waves < 1、占用 < 25% | 拆列/拆行、减小 tile | 冗余读（q/k 重复）会反噬 |
| 减 CTA（合并 launch） | 发数多、每发 waves 小、尾效应 | 多层/多矩阵一次 launch（commit_layers） | 需要指针表/图内静态块 |
| 提 ILP | 依赖链长、每 warp 只有 1 条链 | 一条 token 内 2~4 路独立流，末尾合并 | 寄存器翻倍，可能掉占用 |
| 降依赖 | 串行 scan/前缀和 | 并行 scan、两阶段 | 数值序可能变 |
| 持久化 kernel / 工作队列 | 逐发固定开销、空 CTA 税 | 一次 launch 处理多 tile，队列取活 | 图捕获/同步复杂；owl 实测 decode 净负 |
| cooperative launch / grid.sync | 需要跨 CTA 同步 | cooperative groups | **CUDA graph 不支持**；owl 不走 |
| 软件栅栏 | 持久化 kernel 需要 | sense-reversal + `volatile` | 必须 volatile，否则死锁 |
| 尾波优化 | CTA 数 mod (SM×块/SM) 小 | 调 grid 形状/合并 | 形状变化可能伤合并访问 |

## 3. 指令 / 计算类

| 手段 | 判据 | 做法 | 风险 |
|---|---|---|---|
| 张量核 | 标量 FMA 占主导、SM% 低 | `mma.sync.m16n8k16`（Ampere），f16/bf16 输入 fp32 累加 | 布局/对齐要求；小 m 可能不划算 |
| 降精度 | 带宽/算力双墙 | f16→bf16/fp8，W4A16→W4A8 | 精度门必须过（逐字节/≤N ulp） |
| 减 INT32 | `smsp__inst_executed` 里 INT 比例高 | 预计算索引、用 32 位而非 64 位、循环展开 | 寄存器压力 |
| 消分支/发散 | `branch_efficiency` 低 | 无分支化、谓词、按 warp 分组 | 代码膨胀 |
| 归约 | 每列一次 32-lane 归约 | 多列共用归约树、`shfl` 蝶形 | 数值序改变 ⇒ 逐位门 |
| 展开/流水 | issue 空闲、`not_selected` 高 | `#pragma unroll`、预取深度 2~4 | 寄存器 spill |
| dp4a / int8 | 激活可量化、权重 4/8bit | `dp4a` 在 int8 域累加 | 本仓 W4A8/dp4a 实测输给 marlin（见 §8） |

## 4. 同步 / 共享内存类

| 手段 | 判据 | 做法 | 风险 |
|---|---|---|---|
| 减 barrier | `barrier` stall 高 | 无依赖的 warp 不 barrier；用 warp 内 `shfl` | 正确性（跨 warp 依赖） |
| smem 布局 | bank conflict 计数器高 | padding/swizzle/换手 | 本仓"消 bank 冲突"曾无收益（不是主犯） |
| CTA 级合并存取 | 写回 32 个不同 sector | 一线程 8 个相邻 float（32B） | 需要 smem + barrier |
| 异步 barrier | 计算/装载可重叠 | `cp.async.wait_group` / mbarrier | 复杂度 |

## 5. 发射 / 融合 / 图

| 手段 | 判据 | 做法 | 风险 |
|---|---|---|---|
| epilogue 融合 | 两个核之间只传小张量，且第二个核很便宜 | 把 add/gelu/norm 折进 GEMM 尾部（多输出） | 核变胖，可能掉占用 |
| 多输出单发 | 同输入的小核（gating+sigmoid、conv+q/k/v） | 一个核写多个输出，`t_out`/inout 槽 | ABI/PARAMS 必须与 .cu 严格对位 |
| 多矩阵单发 | 每层 5~6 个 dense 投影、每发都小 | 一次 launch 处理多矩阵（Strata `mmvq_multi`） | 需要统一的权重/激活布局 |
| 多层单发 | 30 层 fold/commit、每层独立 | 指针表 + grid.z，一次 launch | 图捕获下指针表要静态 |
| CUDA Graph | host 发射/同步占比高 | 整步捕获；固定指针/形状 | 不能有 host 工作；D2H 要在图外 |
| 去 host 同步 | 每步 D2H/`cudaDeviceSynchronize` | 设备侧 argmax/accept；批量回读 | 语义要显式（accept 在设备） |
| 减发数 | 发数 × 固定成本 > 计算 | 合发/去掉中间 narrow | **图内没有 8µs 发射税**（本仓证伪） |

## 6. 数据布局类

- AoS ↔ SoA：按"谁被连续读"排；跨距 512B 的 8B 访问是典型病。
- 转置：smem 换手（本仓 GDN 状态写回从 330 GB/s → 目标 850）。
- 对齐：16B 向量化要求起始 16B 对齐；行宽不是 8 的倍数时尾部要退回标量。
- 2B 写（f16 单元素）：能合并成 4B/8B/16B 就合并；否则一个 32B sector 只写 2B。

## 7. 算法 / 结构类

- 少算：跳过空专家/空行（job table、ids 映射）、提前退出、只算可见窗口。
- 分块：chunked/scan 替代逐 token 递推（FLA），但小 T 可能不如递推。
- 分组：按专家/矩阵分组，避免重复读权重；行数少时可能不如逐 entry。
- 融合 norm/gate：能放进 step 尾就放（Strata `gdn_step_norm`）。
- 状态提交：verify 不写状态，由 commit 重放（省 2MB/层）；commit 多层一发。

## 8. 本仓实测负结果库（动手前必看）

| 改动 | 结果 | 根因 |
|---|---|---|
| MoE down `BK=512` | −23% | k 只有 512，单级反而少并行 |
| `__launch_bounds__(128,10)` 提占用 | t=3 32.8→68.3µs | 寄存器溢出（sc/zz 16 组 + 4 累加器是真需求） |
| 核内 O(E) 扫描紧凑档 | e2e 回归 168.7→146.4 | 生产路由散在 0..255，O(E) 依赖链每 CTA ~5µs |
| 每层 MoE 单核（持久化队列） | 净负 | 调度壳 8.57µs/层 > 可省 ≤4µs |
| row-warp（照抄 Strata k_s8_split） | 140µs vs 32.7µs | k=512 太短，每 lane 只有 1 组在飞 |
| HC `BN 32→16` | 劣 29% | 4 个 up warp 覆盖 16 列后一半空转 |
| 标量平铺 mmvq 替换 marlin | 49.7 vs 14.6µs | f16 激活 + 4bit 解包是转换界 |
| W4A8 / dp4a | −11% / −33% | 小 m 下量化开销抵消 |
| warp 特化 / 软件流水 / 让寄存器 | 无收益 | 不是主犯（先用 ncu 判） |
| 消 smem bank 冲突 | 无收益 | 不是主犯 |
| "逐发 8µs 固定开销" | 不存在（图内） | 那是台子 host 发射开销 |

## 9. 改动前的五问

1. 判据是什么（哪个计数器/哪条账）？
2. 预期收益多少 µs/轮（按字节或指令算）？
3. 数值会变吗（逐字节/ulp 门）？
4. 图捕获/并发/TP 会不会坏？
5. 失败怎么回滚（一笔提交/一个开关）？
