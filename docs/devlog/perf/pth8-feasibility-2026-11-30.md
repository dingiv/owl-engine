# PTH8 资源复核：SMEM 硬墙 NO-GO（2026-11-30）

> 目的：在写 PTH8 8 行 verify pack 之前，先钉死 3090 Ti 的
> register file / shared memory 预算。
> 结论：**PTH8 现方案 NO-GO**——REG 166/STACK 8B 过了，但
> 114,944B SMEM > 3090 Ti 的 99KB/block opt-in，`cudaFuncSetAttribute`
> 直接 `CUDA_ERROR_INVALID_VALUE`。代码已回退，只保留本复核。
> 代码工作区：`packages/owl-worktrees/gguf-kvmem`。

---

## 1. pth4 的真实资源

`owl_int8_decode_pth4_pc_split`：

| 项 | 实测 |
|---|---:|
| REG | **137** |
| STACK | 0 |
| threads | **384**（8 compute warp + 4 producer warp） |
| SMEM | **92,544 B**（90.4 KiB） |
| 寄存器/SM | 137 × 384 = **52,608 / 65,536** |
| 输入行 | 4（b0..b3） |
| 输出 | 4 × grp（grp≤6）× D |

来源：`cuobjdump --dump-resource-usage attn__int8_decode.fatbin`。

---

## 2. PTH8 纸面预算

R=8，保持 384 threads（不改成 256）：

| 项 | pth4 | pth8（估） |
|---|---:|---:|
| 输出累加器/线程 | 32 f32 | **64 f32（+32 regs）** |
| REG | 137 | **约 169** |
| 寄存器/SM | 52,608 | **64,896 / 65,536** |
| SMEM | 92,544 B | **114,944 B（112.25 KiB）** |
| occupancy | 1 CTA/SM | 1 CTA/SM |

SMEM 增量逐项：

```text
Q:   32×D  → 64×D        +8,192 B
P:   32×72×2 → 64×72×2   +4,608 B
S:   32×TILE×4 → 64×TILE×4 +8,192 B
QS:  32×8×4 → 64×8×4     +1,024 B
A/M/L: 32×4 → 64×4 各     +384 B
合计 +22,400 B ⇒ 114,944 B
```

**实测硬件上限（`cudaDeviceGetAttribute`，3090 Ti）：**

```text
smem/SM              = 102,400 B（100KB）
smem/block default   =  49,152 B（48KB）
smem/block opt-in    = 101,376 B（99KB）
```

⇒ PTH8 的 **114,944B > 101,376B**，单 CTA 放不下。
编译探针的 `launch_aot` 在 `setattr 114944` 处直接报
`CUDA_ERROR_INVALID_VALUE`，不是代码逻辑错，是硬件上限。

**编译探针结果（R=8，384 threads）：**

| 项 | 实测 |
|---|---:|
| REG | **166** |
| STACK | **8 B**（小 spill） |
| 寄存器/SM | 166×384 = **63,744 / 65,536** |
| SMEM | 114,944 B ❌（上限 101,376） |

寄存器门其实过了（166≤170）；**死在 SMEM**。

**关键判据：**

- 384 threads 时寄存器余量 1,792 个，够；
- 但 3090 Ti 不是 164KB/SM，而是 **100KB/SM**；
- PTH8 的 K/V 双缓冲 64KB + Q 16KB + P 9KB + score 16KB + 其他 7KB
  = 112.25KB，单 CTA 无解。

---

## 3. 为什么不能按设计文档的 256 threads

设计 §3.3 写的是“线程先保持 8 warp / 256 threads”。pth4 实际是 384
threads（8 compute + 4 producer）；256 threads 会把每线程工作量提高
约 1.5–3×：

```text
pth4: 4 行 / 384 线程
pth8: 8 行 / 256 线程 ⇒ 每线程 3× 行数
```

累加器与 QK/PV 临时量会从 32 f32/线程涨到 96 f32/线程量级，
远超 255 寄存器天花板 ⇒ spill 或不可编译。

**PTH8 可行形态 = 384 threads（8 compute + 4 producer），
不是 256 threads。**

---

## 4. 代码改造边界

pth4 的 4 行在代码里是硬编码的（`b0..b3`、`acc[4][2][4]`、
`pass < (has_b2 ? 2 : 1)`、`for p < 4`）。PTH8 应把它变成
`R=8` 的模板/常量：

1. `b0..b7`、`len[8]`、`has[8]`；
2. `acc[8][2][4]`；
3. QK 的 `pass` 从 2 趟变 **4 趟**（每趟一对行：0/1、2/3、4/5、6/7）；
4. softmax 从 `4*grp` 行变 `8*grp` 行（最多 48 行）；
5. PV / 输出 `for p < 4` → `p < 8`；
6. `s_q` 32×D → 64×D，`s_p` 32×PPITCH → 64×PPITCH，
   `s_score` 32×TILE → 64×TILE，`s_qs` 32×8 → 64×8，
   `s_alpha/m/l` 32 → 64；
7. grid y 从 2 组（B=8，每组 4 行）变 **1 组**（8 行），
   grid = 4 Hkv × 1 × 21 nparts = 84 blocks，正好一波 84 SM。

`load_tile16` 的 K/V 页链不变；8 行共享同一前缀页链，这正是 PTH8 的收益来源。

---

## 5. 若要继续 PTH8：只能改 SMEM 形状

现方案（TILE=64、K/V 双缓冲、Q 64×D、score 64×TILE f32）无解。
可行候选：

1. **TILE=32**：K/V 双缓冲从 64KB→32KB，score 16→8KB，P 9→4.6KB，
   总 SMEM ≈ 70KB，能过 99KB；代价是页循环次数 ×2、每 tile 固定开销上升。
2. **单 K/V 缓冲（TILE=64）**：K/V 64→32KB，总 SMEM ≈ 80KB；
   代价是丢掉 producer/consumer 双缓冲，PTH8 的收益可能被流水损失吃掉。
3. **score 存 half**：16→8KB，仍 104KB，不够；必须叠加 1 或 2。

**结论：PTH8 不是“写 8 行循环”那么简单，先要做 TILE=32 / 单缓冲的
SMEM 重构，并重新评估收益。** 在拿到新形状的编译探针前，不写 dispatch，
不改默认 decode 路径。
