# 05 · 本仓案例库（判据 → 处置 → 结果）

> 目的：避免重复踩坑；新问题先在这里找同型。数字来自 3090 Ti / 3080 20G 实测，
> 口径写在每条的"判据"里。**负结果和正结果同样重要。**

## 1. GDN 递推：写回是凶手，waves<1 是形状病

**症状**：Qwen4 decode/verify 里 `owl_gdn_recurrence_varlen_gqa_f16` 每步 810µs
（57 发 × 14.2µs），占 decode 大头；GDN 一族比 Strata 慢 ~2×。

**判据（ncu，42:00）**：DRAM 23.8%、SM 12.3%、L2 44.6%、占用 35.5%、**waves 0.76**；
微核拆账：空核 2.16µs、只装 4.01µs、**装+写 10.30µs**（2MB 写 = 330 GB/s）。

**处置 1（已落地）**：状态存取改 CTA 级合并（smem 换手，32B 整 sector）+ C=4/W=4 几何
⇒ T=5 16.58→12.04µs；e2e decode 167.4→170.4 t/s。
**处置 2（已落地，2026-12-13）**：spec verify 不再写 state（Strata `gdn_verify` 同律
"state NOT written"）——出态由 fold 提交，写 shadow 是白写 2MB/层。
实测 round 11.276→11.133、verify 9.901→9.758（−0.143ms，≈4.8µs/层）。
**剩余**：fold 仍是 30 发独立 launch（10.7µs/层，374GB/s）；Strata 用
`gdn_step_commit_layers_kernel` **1 发/轮 = 141µs = 4.7µs/层（850GB/s）**。
⇒ 下一刀 = 30 层合并成一发 + 无输出档（预期 393→~150µs）。

**教训**：`waves < 1` 时先合并 launch，不要抠单 CTA；"同一份字节，两种发法差 2.3×"。

## 2. MoE down：空 CTA 税与 ids 作业表

**症状**：down grouped GEMM 26~30µs/发，grid=(rows/32, E=256)=16384 CTA，
但 decode/verify 只有 ~24 个专家活跃。

**判据**：台子（`moe_down_bench`，L2 冲刷 + 清零 + 非零硬门）t=3 30.36µs；
grid.y=n（无扫描理想）25.52µs（−16%）；compact O(E) 扫描 26.3µs 但 e2e 回归
（生产路由散在 0..255，每 CTA 多 ~5µs）。ncu：DRAM 49%、占用 47.5%、
33.5% smem scoreboard、寄存器限 7 block。

**处置**：ids 作业表（grid.y=min(n,e)，`ex=(int)ids[blockIdx.y]`）。
**关键工程坑**：改 PARAMS 的 T 槽/标量数会撞 `lower_kernel` 断言 ⇒ 最终接法是
**零 PARAMS 改动**：ids 借 `src_row` 通道、`use_ids` 走 `scatter` 三态（0/1/2）、
grid 决策靠 aux 第 6 项。e2e decode 168.7→170.19（+0.9%）。

**教训**：台子必须 L2 冲刷 + 清零 + 非零门；host µs 不能外推图内。

## 3. GU2（gate|up|SiLU）：已经到带宽墙

**判据**：ncu DRAM **77.5%**、SM 48.3%、占用 32%（寄存器 4 / smem 4）；
t=5 每发 46.3µs 读 ~42MB = 907 GB/s。**判决**：不做（job table 只省空 CTA 税）。

## 4. HC up_mix：占用 9.9% 是假象

**判据**：ncu DRAM 14%、SM 12.8%、占用 9.87%、grid=H/32=64 CTA（<84 SM）。
**尝试**：`BN 32→16`（128 CTA）实测 **11.52 vs 8.91µs（劣 29%）**——4 个 up warp
覆盖 16 列后一半空转、固定成本翻倍。
**结论**：0.70ms/轮只能靠**减发射**（融进相邻 GEMM epilogue / 每层合并），不是调 tile。

## 5. marlin 稠密：已在 850GB/s 地板

**判据**：220 发 / 2.24ms ≈ 850GB/s（3090 Ti 峰值 936 的 91%），按字节与 Strata
稠密（~2.2ms）打平。**五类换核全输**：BN=64 −12%、W4A8 −11%、dp4a −33%、
标量平铺 −71%、几何加宽更差；cfg 只接受 (128,128)。
**教训**：换核前先算"字节地板"；Strata 的优势在**发数/共用激活**，不在单核算术。

## 6. 每层 MoE 单核（持久化工作队列）：壳比省的多

**判据**：软件栅栏（sense-reversal，必须 `volatile`）84 CTA 1.05µs/轮、
336 CTA 2.06µs/轮；工作队列 + per-expert 标志零死锁、全覆盖。
**判决**：调度壳 **8.57µs/层**（launch+sync，设备侧 ~7.5µs）vs 三发 65µs/层、
单核最多省 ≤4µs ⇒ **decode 净负**，停。
**教训**：融合的收益要先减去"壳成本"；图内没有 host 发射税，别把台子 8µs 当收益。

## 7. row-warp（照抄 Strata k_s8_split）：形状不匹配

**判据**：`owl_moe_down_rowwarp8_f16`（一行一 warp、4 行/block、NT token 共享权重）
数值 9.77e-4 通过、最小几何正确；但 t=3 140µs（grid.y=E）→69µs（ids）vs 现核 32.7µs。
**根因**：k=512 ⇒ nsb=2，每 lane 只有 1 组 8B 在飞，延迟打不满；Strata 核假设 k=8192。
**教训**：抄形状先核对 k/N 几何；短 k 下"一 CTA 多行 + 2 k-tile"才是对的。

## 8. QSA 稀疏注意力：L2 读量不是主犯

**判据**：15.5ms/层不是 L2 带宽界，而是 **每 entry 的串行依赖链**（dot→m_new→
exp→acc·resc+p·v ≈30 级）；tok8（8 warp 一 token、L2 读量 1/8）只快 +6%。
**处置**：warp-per-head / tok8 选档（T≥8）；端点裁剪（W 从 1691→每行真实前缀
均值 844）是下一步。
**教训**：L2 读量降 8× 只快 6% ⇒ 先看依赖链和 ILP，不要先看带宽。

## 9. MTP propose 图化：5.2 → 1.37ms

**判据**：eager 时 `spec.propose` 5.22ms，逐轮建表 + 25 槽写 + host 串行；
每步 QSA 表与设备值无关（host O(行数)）。
**处置**：每档 m 一张图（extend + K−1 链步 + 子集头），QSA 表全走输入槽；
子集头 cap 65536→32768（接受率噪声内，head 143→71µs）。
**结果**：round 15.16→11.28，decode 113→171.9；贪心输出与 eager 逐字节相同。
**教训**：先判断"该不该上图"；host 建表 O(行数) 时，设备侧 metadata 核不一定划算。

## 10. 工程坑（会伪装成性能问题）

1. **GPU 锁僵尸**：`/proc/<pid>` 存在但 state=Z ⇒ 卡锁永不清；`pid_alive` 要看
   `/proc/<pid>/stat` 的 state（Z/X/x=死）。起服报"候选全被占"先查这个。
2. **`pkill -f` 自杀**：pattern 会匹配自身命令行；用 PID 列表 kill。
3. **ncu 提权后的 root 进程**：普通 `kill` 无效；`ncu_cli --ps/--reap` 或密码 sudo。
4. **单轮 tok/s 不可信**：共享功耗/暖机/前缀缓存都会造 176→133 的假跌幅；
   用 `--perf-dump` 的 p50。
5. **nsys 不加 `--cuda-graph-trace=node`** = 只看到整图。
6. **台子热态**：背靠背发射把权重烤进 L2，测出 4-6TB/s 假带宽；必须 L2 冲刷。
7. **数值门**：新核先跑逐字节/≤N ulp 对拍，再谈性能；"看起来对"不算。

## 11. 小形状"多矩阵一发"：+45% 但离墙还远（台子判决：不接线）

**症状**：GGUF decode 里一批**每层一发**的小 GEMM 都只有 37~50% 峰：
`hc_up` q6k 8192×256（80 发 × 5.70µs，**302 GB/s**）、`hc_down_inject` 260×8192
（80 × 6.16µs，**367**）、`shexp gate|up` 512×2048（80 × 4.08µs，**273**）、
`shexp down`（40 × 3.39µs，**329**）、`ssm_beta_alpha` 64×2048（30 × 2.72µs，**51**）。
共同点：grid 只有 64 CTA **< 80 SM ⇒ waves < 1**。

**候选手段（按 05 #1 的判决"waves<1 先合并 launch"）**：把一层/多层的同型小矩阵
放进**一次 launch**（同 tile body，grid.y = 矩阵下标，指针表 = Strata
`commit_layers` 同型）。台子 = `tests/dense_multimat_bench.rs`（AWQ g32 系，
6 个稠密矩阵/层）。

**判据**：接线线 = 聚合 **≥520 GB/s**（本仓早前裁决；低于它不如留给 marlin/端到端）。

**实测（2026-12-13，4080）**：
| 臂 | 时间 | 聚合带宽 |
|---|---:|---:|
| A：6 发单矩阵 | 0.131 ms | 162.5 GB/s |
| B：1 发矩阵表 | **0.090 ms** | **235.2 GB/s（+44.8%）** |

**判决：不接线。** +45% 是真的，但离 520 线还差 2.2× —— 说明这些形状的病**不止是
发射数**，而是"每 CTA 的活太少、延迟打不满"（单矩阵 1~1.5 MB/发，1~2 wave 都撑不满）。
要走到墙必须换**marin 级小 m 多矩阵核**（cp.async 多级 + split-K + 跨矩阵共享 A
staging），不是改 grid 维度能解决的。

**教训**：`waves < 1` ⇒ 合并 launch **是必要条件，不是充分条件**；先台子量聚合
GB/s 再决定要不要写核（否则会写一个"看起来 +45%、实则仍不到墙"的核）。
