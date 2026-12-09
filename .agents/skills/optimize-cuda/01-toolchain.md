# 01 · 工具链总览：这台机器上有什么、怎么用

> 配套：`SKILL.md`（操作顺序）、`02-ncu.md`（Nsight Compute 深用）、
> `03-nsys-cupti.md`（时间线/自建报表）、`04-optimization-techniques.md`（优化手段）、
> `05-case-studies.md`（本仓案例）、`06-hardware-limits.md`（峰值常数）。

## 0. 先分清三类问题

| 症状 | 先用的工具 | 看什么 |
|---|---|---|
| 整轮慢，但不知道慢在哪个核 | `nsys` 时间线 / `--perf-dump` | 每核 ms/轮 × 发数、GPU idle、流重叠 |
| 某个核慢，不知道为什么 | `ncu` | SOL%、DRAM/算力、占用率、stall、waves |
| 核已经"看起来很快"，但端到端不涨 | 字节账 + 图账 | 发数、图节点、host 同步、D2H、重复计算 |

**纪律**：先证明 wall ≫ Σkernel（host/图/同步），再进核里。owl 的 `--perf-dump`
（`spec.round` / `spec.verify.step` / `propose.step` 等 mrec）就是干这个的。

## 1. 工具清单（本机路径/权限）

| 工具 | 位置 | 用途 | 备注 |
|---|---|---|---|
| `ncu` | `/usr/local/cuda/bin/ncu`（2026.1.1） | 单核计数器、roofline、PM 采样 | 非 root 需 `NVreg_RestrictProfilingToAdminUsers=0` 或用包装 |
| `ncu-ui` | 同上 | 图形化看 chart/timeline/source | 远程用 `--export` 拷回本地 |
| `ncu_cli` | `codes/scripts/ncu_cli`（`~/.local/bin` 软链） | 非 root 自动 `sudo -n` 提权 | `--ps`/`--reap` 管理残留；`NCU_NO_SUDO=1` 强制直跑 |
| `nsys` / `nsys-ui` | `/usr/local/cuda/bin` | 整轮时间线、graph node、sqlite | 我们主要用 `--cuda-graph-trace=node` |
| CUPTI | `${CUDA_HOME}/extras/CUPTI` | Activity/PC sampling API，自建时间序列 | 需要写 C/C++ 小工具时用 |
| `nvdisasm` / `cuobjdump` | `/usr/local/cuda/bin` | SASS/PTX、寄存器/指令数 | `cuobjdump -sass`、`nvdisasm -c` |
| `compute-sanitizer` | `/usr/local/cuda/bin` | 访存越界/未初始化/竞争 | 定位"核崩/NaN"第一工具 |
| `nvidia-smi` / DCGM | 系统 | 时钟/功耗/温度/占用 | 多卡共享功耗会压时钟，A/B 必须记录 |
| `nvidia-smi dmon` | 系统 | 秒级功耗/时钟时间序列 | 解释"同一二进制为何掉速" |

**权限**：本机 ncu 默认只允许 admin；`ncu_cli` 走 sudoers 放行（`install-ncu-sudoers.sh`）。
提权后 `-o *.ncu-rep` 属主是 root，清理要 `sudo rm`。

## 2. 十条命令（够日常）

```bash
# 1) 整轮时间线（图内逐核；owl 必须）
nsys profile --trace=cuda,nvtx,osrt --cuda-graph-trace=node --sample=none \
  --cpuctxsw=none -o /tmp/run ./target/release/server -p profiles/...

# 2) 从 nsys 出核汇总（不用开 GUI）
nsys stats --report cuda_gpu_kern_sum /tmp/run.nsys-rep | head -40

# 3) 单核 full 采集（最慢、最全）
ncu_cli --set full --kernel-name owl_gdn_recurrence_varlen_gqa_f16 \
  --launch-count 1 -o /tmp/gdn.ncu-rep ./target/release/server ...

# 4) 只要时间轴采样（"时间占用图"）
ncu_cli --section PmSampling --section PmSampling_WarpStates \
  --kernel-name <核> --launch-count 1 ./binary

# 5) Roofline 图（判断到没到极限）
ncu_cli --section SpeedOfLight_RooflineChart --kernel-name <核> ./binary

# 6) 自定义指标（CSV）
ncu_cli --metrics gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum,\
sm__warps_active.avg.pct_of_peak_sustained_active,launch__waves_per_multiprocessor \
  --csv --kernel-name <核> ./binary

# 7) SASS + 寄存器/指令
cuobjdump -sass ./target/release/server > /tmp/sass.txt
nvdisasm -c kernel.cubin | head -80

# 8) 功耗/时钟（与性能同窗）
nvidia-smi dmon -s pucvmet -d 1

# 9) 访存/竞争
compute-sanitizer --tool memcheck ./binary

# 10) owl 自己的逐核账（首选，零 profiler 开销）
./target/release/server ... --perf-dump /tmp/x.csv --perf-level host
```

## 3. 读数的三个层次

1. **时间**：每核 ms/轮 = 发/轮 × µs/发。先看总量，再看有没有"发数巨大但每发很小"
   （launch 地板）或"每发巨大但发数少"（单核效率）。
2. **字节/FLOP**：`bytes / time` 得有效 GB/s，与峰值比；`FLOPs / time` 得 TFLOPS。
   低于峰值 60% ⇒ 先怀疑形状/占用/访存，不怀疑算术。
3. **形状**：grid/block、每 SM 的 CTA 数、waves、寄存器/smem 限制、stall 分类。
   **waves < 1 或占用 < 25% 时，任何"算术优化"都是次要的。**

## 4. 常用"真相源"

- 理论峰值/带宽：`06-hardware-limits.md`（3090 Ti / 3080 20G / 4080S）。
- 我们自己的历史判据：`05-case-studies.md`，先看有没有同型负结果。
- ncu 的 `--query-metrics` 可列出当前驱动支持的所有计数器；不要凭记忆拼名字。
- CUDA graph 下 nsys 默认只记整图；**必须加 `--cuda-graph-trace=node`** 才有逐核。
  部分核（marlin/cutlass/cuBLAS/cuBLASLt）不进 owl 的 `capnode` 普查，以 nsys 为准。
