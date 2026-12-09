# 06 · 硬件峰值与 roofline 常数（本机）

> 用途：给"到极限没有"提供分母。**标称值是上限，持续值更低**；跨卡比较用同一口径。
> 拿不准就跑 `01-toolchain.md` 的带宽/算力微核校准（本文末）。

## 1. 三张卡的常数（标称，仅作判据）

| | RTX 3090 Ti | RTX 3080 20G（魔改） | RTX 4080 SUPER |
|---|---:|---:|---:|
| SM / CUDA | 84 / 10752 | 68 / 8704（估） | 80 / 10240 |
| Boost 时钟 | ~1860 MHz | ~1710 MHz | ~2550 MHz |
| 显存 | 24G GDDR6X 384-bit | 20G GDDR6X 320-bit | 16G GDDR6X 256-bit |
| **HBM 带宽（标称）** | **936 GB/s** | **~760 GB/s** | **736 GB/s** |
| L2 | 6 MB | 5 MB | 64 MB |
| FP32 (CUDA) | ~40 TFLOPS | ~30 TFLOPS | ~52 TFLOPS |
| FP16/BF16 tensor（dense） | ~80 TF | ~60 TF | ~208 TF |
| TF32 tensor（dense） | ~40 TF | ~30 TF | ~104 TF |
| INT8 tensor（dense） | ~160 TOPS | ~120 TOPS | ~416 TOPS |
| PCIe（本机实测） | Gen3 x8 = 6.5 GB/s / x16 = 13.1 GB/s | 同左 | x16 = 13.1 GB/s |

- 3090 Ti / 3080 的 PCIe 是 **Gen3**：01:00(3080)、41:00(3090) 为 x8；
  C1:00(3080)、42:00(3090)、81:00(4080) 为 x16。
- 3080 20G 是魔改卡，SM/带宽以 `nvidia-smi -q` + 微核实测为准，不要照抄 3080 Ti。
- **多卡共享功耗预算**：一张卡满载会压另一张的 boost（实测 42:00 满载时 41:00 decode
  176→133）。报告必须写时钟/温度；A/B 用 p50。

## 2. Roofline：我们的形状几乎全在带宽侧

算术强度 `I = FLOPs / bytes`；3090 Ti FP16 tensor 的脊点
`I* ≈ 80e12 / 936e9 ≈ 85 FLOP/B`。

| 形状 | 近似 I (FLOP/B) | 判决 |
|---|---:|---|
| GEMV（m=1，W4A16） | ~4（2 FLOP / 0.5 B） | **纯带宽** |
| GEMM m=5（W4A16） | ~20 | **带宽** |
| GEMM m=64（W4A16） | ~256 | 进入算力侧 |
| attention（长 ctx） | 随 T 增长 | 先看 QK/PV 的 IO |
| elementwise | <1 | **纯带宽** |

结论：**decode/verify 的所有权重矩阵乘都是带宽题**。判据是有效 GB/s，不是 TFLOPS。
"换更大 tile/更高占用"只在能提高有效带宽时才有意义。

## 3. 本仓常用字节账（拿来算地板）

- MoE 专家（Qwen4，W4A16 g32，H=2048，I=512）：
  - gate+up：`2 × 512 × 2048 × 0.5B = 1 MiB/专家`
  - down：`512 × 2048 × 0.5B = 0.5 MiB/专家`
  - 每层 k 个活跃专家 ⇒ `k × 1.5 MiB`；40 层 ⇒ `60 × k MiB/轮`。
- GDN 递归态：`nv(32) × 128 × 128 × 4B = 2 MiB/层`；conv 态 ~98 KiB/层。
- lm_head（int8，全表）：0.508 GB/次；子集 32768 行 ≈ 67 MB/次（71µs @ 3090 Ti ≈ 944 GB/s）。
- KV：主池 10.6 KB/token + MTP 链 2.0 KB/token（本档 per_tok 12648 B）。
- 每轮 KV/状态搬运的上限：链 2 MB × 30 层 = 60 MB；copy 在 8.9 GB/s（x8 卡）下 ≈ 6.7 ms
  ⇒ **paged 档的搬页是硬地板，必须靠驻留/零拷贝摊掉**。

## 4. 有效带宽/算力怎么算

- 有效带宽 = `(dram__bytes_read.sum + dram__bytes_write.sum) / gpu__time_duration.sum`。
- 峰值占比优先用 ncu 的 `dram__throughput.avg.pct_of_peak_sustained_elapsed`
  （它已扣掉持续上限，比"标称 936"更真实）。
- 算力占比：`sm__throughput.avg.pct_of_peak_sustained_elapsed`；
  张量核用 `sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active`
  （不同架构名字略有差异，`--query-metrics` 查）。
- 判据门槛（经验）：
  - 带宽 ≥ 80% 峰值 ⇒ 带宽墙，别再抠访存；
  - 60~80% ⇒ 还有 10~20% 空间（形状/占用/重复读）；
  - < 50% 且 stall 高 ⇒ 延迟/形状，先加并行/合并 launch。

## 5. 自己校准（每换一张卡/驱动跑一次）

```bash
# 1) 带宽：读+写大缓冲（≥ L2 的 4 倍），记 有效 GB/s
#    简化判据：cudaMemcpy D2D / 自己写 float4 copy 核，测 3 次取中位
# 2) 算力：mma.sync m16n8k16 循环，算 TFLOPS（f16 输入 fp32 累加）
# 3) L2：不同缓冲大小的随机读带宽拐点
# 4) 时钟/功耗：nvidia-smi dmon -s pucvmet -d 1（与基准同窗）
```

- 校准结果记进本文件或 `roadmap.local`，以后所有"峰值占比"都用它。
- 校准与生产同卡同驱动同功耗状态；否则分母不可比。

## 6. 已知的"分母陷阱"

1. 标称带宽是理论值（21 Gbps × 位宽），实际持续值低 5~15%；
   3090 Ti 上 850 GB/s 已经是 91% 标称，不要拿 936 当可达值。
2. 多卡同时跑时 boost 会掉；同一天不同时段的数据不可直接比。
3. 3080 20G 魔改卡没有官方规格，SM/带宽/ROP 都可能与 3080 Ti 不同。
4. PCIe 是 Gen3：x8 卡上的搬页/权重流地板是 6.5 GB/s，别按 Gen4 算。
5. MTP/DFlash2 的 draft 权重和 head 是额外的字节账，不能只算主模型。
