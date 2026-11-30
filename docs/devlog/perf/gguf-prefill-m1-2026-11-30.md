# GGUF 长上下文 prefill M1：MMQ2 定位（2026-11-30 晚）

> 目标：验证 `int8-longctx-optimization-design-2026-11-30.md` §2 的
> “MMQ2 41s、比 FP8 慢 2s”是否真实；确定 M2 刀口。
> 环境：单 3090 Ti（GPU2，`GPU-89dffb90…`），同一 `perf,cupti` 二进制，
> 同一 113,361-token prompt，INT8/FP8 交替各 3 次；GPU1 上其他会话的服务未动。

---

## 1. 结论先行

1. **MMQ2 实际约 53.5s（INT8）/ 51.2s（FP8），不是 41s。**
   旧读数被 `gpu.kern` 的 **每 tag 4096 样本环**截断：
   `owl_mmq2_iq4xs_j128` 实际 11,816 发，只留下 4,096 发，`drop=7,720`；
   必须用 `avg_ms × (count + drop)` 还原。
2. **MMQ2 的 2.3s dtype 差不是核代码差异。**
   两臂的 `owl_mmq2_*` 计数、J/I、权重、激活量化布局完全相同；
   差因是 **320W 功耗墙下的 SM 时钟**：INT8 运行 p50 **1620MHz**，
   FP8 运行 p50 **1725–1740MHz**。INT8 attention 功耗形状更“尖”，
   把后续 MMQ2 一起压到低频。
3. **MMQ2 不是 HBM 带宽 bound。**
   IQ4_XS 27.1s、约 14.9GB/s；Q5_K 4.4s、约 26.5GB/s。
   按 2048-token chunk 估算，IQ4_XS 约 **115 TFLOPS（int8 MMA 等效）**，
   Q5_K 约 **158 TFLOPS** ⇒ IQ4_XS 的反量化/码本路径是主要低效点。
4. 当前 prefill 账（113,398 prompt）：
   - INT8：wall 95.2–95.9s，GPU Σ 92.0–92.5s = **MMQ2 53.5s + attention 31.1s + 其他 7.7s**；
   - FP8：wall 99.2–100.0s，GPU Σ 95.7–96.5s = **MMQ2 51.2s + FI 38.4s + 其他 6.6s**；
   - INT8 prefill 1186.4 t/s vs FP8 1138.1 t/s，**+4.2%**。
5. 要达设计目标 1260 t/s（+10% vs FP8），需再省约 **5.5s**；
   最大单点是 **IQ4_XS 27.1s**（29% GPU），其次是 attention 31.1s（34%）。

---

## 2. 交替 A/B 原始读数

同一 prompt `sha=2622fdec07f4b5be`，113,361 tokens（chat 包装后 113,398），
`max_tokens=128`、`ignore_eos=true`、greedy、DFlash d7、J8、prefill split 4×2048。

| run | KV | prefill t/s | TTFT | GPU Σ(corrected) | MMQ2(corrected) | attention |
|---:|---|---:|---:|---:|---:|---:|
| 1 | INT8 | 1183.4 | 95.90s | 92.52s | 53.67s | 31.12s |
| 2 | FP8 | 1135.1 | 99.98s | 96.49s | 51.44s | 38.45s |
| 3 | INT8 | 1185.4 | 95.75s | 92.46s | 53.62s | 31.09s |
| 4 | FP8 | 1135.1 | 99.99s | 96.32s | 51.25s | 38.47s |
| 5 | INT8 | 1190.5 | 95.34s | 91.99s | 53.34s | 30.94s |
| 6 | FP8 | 1144.0 | 99.21s | 95.66s | 50.99s | 38.19s |

INT8 mean **1186.4**，FP8 mean **1138.1** ⇒ **+4.2%**。
MMQ2 差 **+2.3s / +4.5%**；attention 差 **−7.3s / −19%**。

### 2.1 为什么旧账是 41s

`/debug/perf/epoch/json/gpu.kern` 每 tag 只保留 4096 个样本（环形驱逐最旧）。
`owl_mmq2_iq4xs_j128` 在 113k 冷 prefill 上有 11,816 发（211 个 IQ4_XS 张量 × 56 chunk）：

```text
count=4096  drop=7720  avg=2.298ms
真实 total ≈ 2.298ms × (4096+7720) = 27.15s
```

旧表把它当 9.4s，于是 MMQ2 家族看起来只有 41s；实际 53.5s。
**后续所有 `gpu.kern` 总量都必须带 `drop` 还原，或只看均值/单发。**

---

## 3. 时钟证据（H1）

`nvidia-smi` 0.5s 采样，窗口 = 整个请求：

| run | KV | SM p50 | SM min/max | 功耗 p50 | 温度 p50 |
|---:|---|---:|---:|---:|---:|
| 1 | INT8 | 1620 MHz | 1365 / 1980 | 318.3W | 55°C |
| 2 | FP8 | 1740 MHz | 1380 / 1995 | 316.3W | 56°C |
| 3 | FP8 | 1725 MHz | 1380 / 2040 | 316.2W | 57°C |
| 4 | INT8 | 1620 MHz | 1335 / 2040 | 317.8W | 57°C |

GPU 功耗上限 = **320W**（`power.limit=320.00W`，max=480W）。
两臂都贴着功耗墙，但 INT8 attention 让 SM 时钟中位数低约 **7%**；
MMQ2 平均只慢 **4.5%**，方向一致。

**判定：**

- **H1 成立（时钟/功耗耦合）**：不是随机测量污染，也不是核代码；
- **H2 否**：`owl_mmq2_quant_*` 总时 INT8 115ms vs FP8 107ms，差 8ms，解释不了 2.3s；
- **H3 否**：两臂 J=128、I=128、计数逐型相同；
- **H4 否**：IQ4_XS 15GB/s、Q5_K 27GB/s，远低于 936GB/s；
- **H5 待细化**：IQ4_XS 与 Q5_K 的效率差是下一层问题（见 §4）。

---

## 4. MMQ2 每型账（INT8，corrected）

| 型 | 发数 | 总时 | 单发 | 估算 TFLOPS | 估算 GB/s |
|---|---:|---:|---:|---:|---:|
| IQ4_XS | 11,816 | **27.15s** | 2.298ms | **114.8** | 14.9 |
| IQ3_S | 2,576 | 8.68s | 3.371ms | 99.3 | 10.4 |
| Q4_K | 3,080 | 5.42s | 1.758ms | 95.0 | 13.1 |
| Q5_K | 2,800 | 4.43s | 1.583ms | 157.8 | 26.5 |
| IQ3_XXS | 952 | 3.19s | 3.354ms | 102.5 | 9.6 |
| IQ2_S | 392 | 1.66s | 4.244ms | 86.0 | 6.7 |
| Q3_K | 448 | 1.56s | 3.490ms | ~274* | 28.8 |
| IQ2_XS | 112 | 0.45s | 4.052ms | 90.0 | 6.4 |

\* Q3_K 的分子含未参与 MMQ2 的 `token_embd`，TFLOPS 上界失真；只看 IQ4_XS/IQ3_S/Q4_K 的相对关系。
“TFLOPS” = `2 × 该型权重元素数 × 2048 × 56 / 时间`，int8-MMA 等效值，不是 fp16 峰值。

读法：

- IQ4_XS 占 MMQ2 的 **51%**，单发 2.3ms；
- Q5_K 的等效算力是 IQ4_XS 的 **1.37×**，说明 IQ4_XS 的码本反量化/布局比 K-quant 贵；
- 所有型都远低于 HBM 峰值 ⇒ **不是搬权重慢，是反量化+MMA 流水**；
- IQ4_XS 核资源 = **254 regs / 256 threads / 1 CTA/SM**（`cuobjdump`），
  已在寄存器天花板；没有第二 CTA 的空间。

---

## 5. 对设计文档的修正

`int8-longctx-optimization-design-2026-11-30.md` §2.1 的
“MMQ2 家族合计约 40–41s / INT8 比 FP8 慢约 2s”应改为：

```text
MMQ2 家族：INT8 53.5s / FP8 51.2s（+4.5%）
其中 IQ4_XS：27.15s / 25.9s（+4.8%）
差因：320W 功耗墙下的 SM 时钟，不是 MMQ2 代码 dtype 分支。
```

因此 M2 的“41→35s”目标不成立；按真实 53.5s，-15% = **45.5s**。
若只做 IQ4_XS：27.1s→22s 可省 5.1s，恰好覆盖到 1260 t/s 的大部分缺口。

---

## 6. 下一步候选（待拍板）

1. **IQ4_XS 深挖（推荐）**：27.1s，115 TFLOPS，254 regs；
   做“权重反量化复用 / persistent CTA”原型，目标 27→22s。
   风险高，但这是最大单点。
2. **Attention split 核**：31.1s；先做 Bc=64/page-pair 或 split 形状，
   目标 31→27s；受 255 regs 限制，风险中。
3. **功耗/时钟策略**：320W→400W 或锁频，立即 5–10%，但改变运行条件，
   不能当代码优化交付。
4. **调整目标**：1260→1220 t/s，先做 pth8/AL 质量与 decode。

---

## 7. 复现

```bash
cd packages/owl-worktrees/gguf-kvmem
GDN_TRITON_PY=../owl/crates/kernels/.venv/bin/python \
  cargo build --release -p server --features perf,cupti

python3 tools/fixture/gguf_prefill_ab.py \
  --kv int8 --ctx 113500 --tokens 128 --port 8140 \
  --device GPU-89dffb90-d810-7ce7-f649-60d781508f21 \
  --out /tmp/owl-m1-113k/1-int8 \
  --log /tmp/owl-m1-113k/1-int8.log \
  --context-file /tmp/owl-m1-113k/context.txt
```

`gpu.kern` 解析必须带 `drop`：

```text
真实 total ≈ avg_ms × (count + drop)
```

NCU 不可用：`ERR_NVGPUCTRPERM`（当前用户无 GPU 性能计数器权限）。

---

## 8. IQ4_XS 深挖第一探（2026-11-30 深夜）

### 8.1 强制 J=64 的诊断失败

为量“把 J 减半、dequant 次数翻倍”的代价，临时把 `mmq2_j(m>=128)` 强制成 64；
2k 冷 prefill 直接 `CUDA_ERROR_ILLEGAL_ADDRESS`（`owl_mmq2_iq4xs_j128` 分配后
htod/写回失败），**已回退**。J=64 只在 64..127 token 的尾块走，不能拿来跑
m=2048 的整块；该路径的几何/共享内存假设不适合大 m。
⇒ 这次没有拿到 J 敏感度数据；也提醒：**J=64 尾块路径需要单独的 live 门**。

### 8.2 SASS 静态账（`owl_mmq2_iq4xs_j128`）

`cuobjdump -sass` 单核静态指令计数（未乘线程/循环）：

| 指令 | 数量 | 说明 |
|---|---:|---|
| FFMA | 1024 | 每输出/每 K tile 的 scale 累加（主体） |
| LDS | 416 | 共享 X/Y 读 |
| IMAD | 399 | 地址/索引 |
| **PRMT** | **288** | IQ4_XS 码本查表（6 PRMT / 8 值） |
| IMMA | 256 | int8 MMA |
| IADD3 | 199 | 地址 |
| LOP3 | 187 | 掩码/选择 |
| STS | 145 | 反量化写共享 |
| SHF | 131 | 移位 |
| LDG | 128 | 权重/表载入 |

资源：**254 regs / 256 threads / 1 CTA/SM**（无第二 CTA 空间）。

### 8.3 为什么微优化救不了

每个 IQ4_XS 权重元素在每个 2048-token chunk 里被 **16 个 m tile 各反量化一次**
（J=128 ⇒ ntx=16）。整段 prefill 的反量化元素量约：

```text
13.6B 权重 × 16 m tiles × 56 chunk ≈ 12.2T 元素
```

按 6 PRMT / 8 值 ≈ **9.2T PRMT**；27.1s ⇒ **339G PRMT/s**。
84 SM × 4 scheduler × 1.62GHz ≈ 544G inst/s 的发射上限 ⇒
**仅 PRMT 就吃掉约 62% 的发射槽**。再叠加 FFMA/LDS/STS/IMMA，
115 TFLOPS 是“指令发射 + 码本”地板，不是 HBM 地板。

- 256 项共享表：4 次 load + 组合指令，替代 6 PRMT，指令数不降；
- 16 字节码本已经在寄存器/只读缓存，`prmt` 已是该表的最小选择；
- J=256 可把反量化减半，但输出累加器宽度翻倍，254 regs 已到顶；
  要落地只能把累加器放 shared/global（精度或带宽代价）。

**结论：IQ4_XS 在 320W、单 3090 Ti 上的 27.1s 已接近该核型的地板。**
要把 prefill 推到 1260，只有三条路：

1. **换更便宜的 5-bit 预填格式**（Q5K 单元素效率 1.38×，但 +2.1GB 权重）；
2. **放开功耗/锁频**（320W→400W，非代码）；
3. **J>128 的自定义核 + shared/global 累加器**（研究型，3–5 天起，风险高）。

继续在 IQ4_XS 的 `prmt/表` 上做微优化，预期收益 <3%，不建议。
