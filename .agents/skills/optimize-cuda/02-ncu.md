# 02 · Nsight Compute（ncu）深用：从单核到"时间占用图"

> 目标：把一个核的"为什么慢"拆成 **SOL / 访存 / 占用 / 指令 / 停顿 / 波次** 六本账，
> 并能回答"它到极限没有"。命令统一用 `ncu_cli`（非 root 自动提权），下面写 `ncu_cli`。

## 1. 先选 section，不要无脑 `--set full`

| section | 回答什么 | 代价 |
|---|---|---|
| `SpeedOfLight` | SM/DRAM/L2/算力 各自 %峰值 | 低（默认） |
| `Occupancy` | 理论/实测占用、限制项（寄存器/smem/warps/block） | 低 |
| `LaunchStats` | grid/block、waves、每线程寄存器、smem | 低 |
| `WarpStateStats` | 停顿分类（scoreboard/barrier/issue...） | 中 |
| `MemoryWorkloadAnalysis(_Chart/_Tables)` | 读/写字节、sector 命中、L1/L2 分布 | 中 |
| `SchedulerStats` | issue slot 利用率、eligible warps | 中 |
| `InstructionStats` | 指令混合、每指令周期、INT/FP 比例 | 中 |
| `SourceCounters` | **PC sampling 到 SASS 行**的 stall/采样 | 高 |
| `PmSampling` / `PmSampling_WarpStates` | **按时间采样**的 SOL/DRAM/占用/停顿序列 | 中（多 pass） |
| `SpeedOfLight_RooflineChart`（+ Hierarchical*） | Roofline 图：算术强度 vs 峰值 | 中 |
| `WorkloadDistribution` | 各 SM/warp 的工作分布（负载不均） | 中 |
| `--set full` | 上面全都要 | 最高，生产大核慎用 |

**推荐阶梯**：`SpeedOfLight+Occupancy+LaunchStats` → 有疑点再加 `WarpStateStats`
→ 访存疑点加 `MemoryWorkloadAnalysis` → 指令疑点加 `SourceCounters` →
要"极限图/时间轴"再加 `Roofline`/`PmSampling`。

## 2. 六本账怎么读（判据）

### 2.1 SOL（SpeedOfLight）
- `SM %`、`Memory %`、`DRAM %`、`L2 %`、`Compute (Pipe) %`。
- **判断**：任一 ≥ 80% = 接近该单元上限；都 < 50% 且 stall 高 = 延迟/形状问题；
  SM 高但 DRAM 低 = 计算密集；DRAM 高但 SM 低 = 带宽墙。
- 注意 `% of peak sustained` 是**持续峰值**，不是标称峰值；跨卡比较用同一 section。

### 2.2 占用率（Occupancy）
- `Achieved Occupancy` vs `Theoretical`；`Block Limit Registers/SMEM/Warps/Blocks`。
- **限制项 = 下一刀的方向**：寄存器限 ⇒ 减寄存器/`__launch_bounds__`（先验证不溢出）；
  smem 限 ⇒ 减缓冲/换 tile；warps 限 ⇒ 改 block 形状。
- 经验：占用 < 25% 时，延迟隐藏不足；此时先加并行度（更多 CTA/更小 tile），
  不要先抠指令。但**占用不是越高越好**——见 `05-case-studies.md` 的 HC BN=16 负结果。

### 2.3 波次（waves）
- `LaunchStats` 的 `waves_per_multiprocessor`。
- **< 1 波 = 有 SM 在空转**：优先合并 launch / 增大 grid / 跨层合并（commit_layers），
  而不是优化单 CTA。
- 尾波：总 CTA 数 mod (SM×每SM块数) 越小，尾效应越贵；小核尤其明显。

### 2.4 访存（MemoryWorkloadAnalysis）
- `dram__bytes_read.sum` / `dram__bytes_write.sum` = **真实字节**（含重复读）；
  用它算有效 GB/s，而不是"权重文件大小 / 时间"。
- sector 命中：每个 32B sector 是否被用满；`l1tex__t_sectors...` 与请求数比值。
- 典型病：跨距 512B 的 8B 访问（一条指令打 32 个 sector）、行内 2B 写、非合并写回。
- 读多写少 vs 读写各半：写回往往更贵（见 GDN recurrence 案例）。

### 2.5 指令（InstructionStats / SourceCounters）
- `Warp Cycles Per Issued Instruction`、`Executed Ipc`、`Issue Slots Busy`。
- Ampere 的 INT32 是 FP32 的**半速**通道；地址计算/循环变量太多会把 FP 通道挤掉。
- `SourceCounters` 的 PC sampling 能指到 SASS 行；若驱动禁用 PC sampling，
  退化成 `WarpStateStats` + 手工看 SASS。

### 2.6 停顿（WarpStateStats）
- 常见：`long_scoreboard`（等 global/L1）、`short_scoreboard`（等 smem）、
  `barrier`、`mio_throttle`、`lg_throttle`、`not_selected`、`imc_miss`。
- **> 30% 单一 stall = 形状问题**（依赖链太长/并行度不足/合并访问差），不是"算术慢"。

## 3. "时间占用图"到底怎么出

ncu 的 `PmSampling` 是**按时间采样**的（内核执行期间每 N cycle 采一次），不是整轮 Gantt：

```bash
ncu_cli --section PmSampling --section PmSampling_WarpStates \
  --kernel-name owl_gdn_recurrence_varlen_gqa_f16 --launch-count 1 \
  --csv --page raw ./target/release/server ...
```

得到的是 `时间 → SOL/DRAM/occupancy/stall` 的序列；在 `ncu-ui` 里就是 timeline 面板。
**整轮的时间占用图**要 nsys + ncu 合起来：

1. `nsys`（`--cuda-graph-trace=node`）导出 sqlite；
2. 按 `graphId`/`kernel` 聚合出每核 `start/end/duration/launches`；
3. 用 ncu 的每核 occupancy/DRAM% 做颜色/列，画成 Gantt 或堆叠条；
4. 常见自建脚本：`sqlite3 → TSV → python（matplotlib/ASCII）`。SQL 见 `03-nsys-cupti.md`。

> 结论必须落到一句话：**"这 X µs 里，Y% 的时间在等 Z"**。没有这句话的图只是装饰。

## 4. 常用 metrics 清单（复制即用）

```bash
--metrics \
gpu__time_duration.sum,\
dram__bytes_read.sum,dram__bytes_write.sum,\
dram__throughput.avg.pct_of_peak_sustained_elapsed,\
sm__throughput.avg.pct_of_peak_sustained_elapsed,\
sm__warps_active.avg.pct_of_peak_sustained_active,\
launch__waves_per_multiprocessor,\
launch__registers_per_thread,\
smsp__inst_executed.sum,\
smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct,\
smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct,\
smsp__warp_issue_stalled_barrier_per_warp_active.pct
```

- 有效带宽 = `(dram__bytes_read + dram__bytes_write) / gpu__time_duration`。
- 峰值占比优先看 `dram__throughput...pct_of_peak_sustained_elapsed`
  （比手算更稳）。
- `--query-metrics` 查当前驱动可用名；不同架构名字会变。

## 5. 坑（本机反复踩过）

1. **CUDA graph**：ncu 默认按整图 replay；要逐核必须 `--cuda-graph-trace=node`（nsys 同理）。
   ncu 对 graph 的 replay 可能改变时序 ⇒ 只信"核内"指标，不信绝对墙钟。
2. **PC sampling 可能被驱动禁用**：`SourceCounters` 报 not supported 时退回
   `WarpStateStats` + `cuobjdump -sass`。
3. **多 pass 会多次执行**：有状态的核（写 KV/state）不要直接 `--set full` 采生产实例，
   用台子或只采纯核；否则观测污染数据。
4. **时钟/功耗**：多卡共享功耗预算，同卡不同负载下 clock 会变；报告写"clock/温度"。
5. **`-o` 报告属主**：提权后是 root，清理 `sudo rm`。
6. **`--kernel-name` 是 demangled 子串**；模板核用 `<` 前的名字或正则 `--kernel-name-base demangled`。
7. **ncu 的 `% peak` 与标称峰值不同**：3090 Ti 标称 936 GB/s，持续峰值更低；
   跨卡比较用同一 section 的百分比，不要混用。
