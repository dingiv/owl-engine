# Qwen4 Routed Experts W4A8（30/40 系通用）— 施工与结案（2026-12-06）

> 前置：`qwen4-w4a8与kv-fp8-int8-接入-调研-2026-12-06.md` §2。
> 工作树 `packages/owl-worktrees/qwen4-35b-a3b`（`feat/qwen4-35b-a3b`）。
> 全部未提交。

## 0. 一句话

routed expert 的 grouped GEMM 现在有 **W4A8 臂**：AWQ-INT4 权重（**零重排**，
同一 bank）+ per-token int8 激活 + **按 k32 组**的 int32 MMA→f32 epilogue。
真机门 `W4A8 vs W4A16 < 0.7% ref`；4080/2.6k prompt 的 **首 token 28.06 → 23.16 s
（−17.5%，prefill ≈ +21%）**；语义金标 3/3。

## 1. 算术（为什么必须"per-group epilogue"）

```
y[t,r] = a_s[t] · Σ_g  s[r,g] · Σ_{k∈g} (q[r,k] − zp[r,g]) · a_i8[t,k]
```

- `s[r,g]` 沿 k 分组变化 ⇒ 不能像 W8A8（per-row 权重缩放）那样收尾一次乘；
- 一组（k32）正好一条 `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`
  （8 KiB 之外零额外），epilogue 每元素一次 `f32 += s[n,g]·i32`；
- 一组 8 发 mma 覆盖 8×4096 = 32K MAC，epilogue 只有 32 个标量 FMA ⇒ <4% 开销。

**踩过的坑（唯一算术差异点）**：scale 必须按 **C fragment 的输出列**（由 `t4`
决定）取，**不是**本 lane 的 B 列（`g`）。W4A16 在 B 反量化时就把 scale 贴到 B
值上，所以从来没有这层映射；照抄"用 `ss[stage][jg][n0]`"会得到 80% 相对误差。

## 2. 改动

| 文件 | 内容 |
|---|---|
| `crates/kernels/cu/elems/moe_expert_w4a8.cu`（新） | `owl_moe_expert_gemm_w4a8_f16` / `..._map_f16`（两波）+ `owl_moe_quant_i8_row_f16`（per-token int8，**无全局因子**）。Tile 与 W4A16 同几何（BM=64/BN=128/BK=64，256 线程），A/B 走寄存器预取 + 双缓冲 |
| `crates/kernels/src/ops/elems.rs` | 三个 KernelSpec（`MoeExpertGemmW4a8F16` / `...MapF16` / `MoeQuantI8RowF16`） |
| `crates/kernels/src/driver.rs` | `elems.moe_expert_gemm_w4a8{,_map}_f16` / `elems.moe_quant_i8_row_f16` 三个 pick |
| `crates/models/src/ops.rs` | 三个 `SemanticKernel` + 名字 |
| `crates/models/src/layers/moe/expert_gemm.rs` | `moe_quant_i8_row()` / `moe_expert_gemm_w4a8()` / `moe_expert_gemm_w4a8_map()`（后者可写既有块 `dst`，供两波共用 `ye`） |
| `crates/models/src/layers/moe/paged.rs` | `PagedQuant::AwqG32A8`；两波前填（`expert_waves_map`）里 gate/up 走 A8、`act` 再量化后 down 走 A8；`slot_ids`/`two_wave`/`scatter` 判定同步 |
| `crates/models/src/formats/qwen4_load.rs` | `pack-quantized` 接受两个 AWQ 变体 |
| `crates/engine/src/mem/expert_pool.rs` | A8 复用 `build_awq`（bank 布局逐字节相同） |
| `crates/engine/src/service/boot.rs` | `(Qwen4Awq, w4a8) → AwqG32A8`；`(Qwen4Awq, w4a16) → AwqG32`（旧档基线可复跑） |
| `crates/engine/src/tests_qwen4.rs` | `OWL_QWEN4_PAGED_QUANT=w4a16\|w4a8`；`OWL_QWEN4_BENCH_PROMPT`（prefill 计时档） |

## 3. 门

- **核级（新）** `moe::paged::gpu_tests::awq_w4a8_matches_w4a16`：同 bank / 同路由，
  `gate→up→silu·mul→down` 全链 W4A16 vs W4A8 —— `max|Δ| = 6.9e-4`（`max|ref| = 1.05e-1`，
  0.66%）；`OWL_W4A8_TEST_EXACT=1`（±0.5 精确量化）时 2.3e-3。
- **核级（新）** `w4a8_plain_probe`：单 GEMM vs **host 手算参考**（含 zp/非均匀
  scale），W4A8 与 W4A16 **同误差**（2.8e-3 = f16 输出舍入）。
- 语义金标（4080 + AWQ + fp8 KV + `PagedQuant::AwqG32A8`）：3/3（391 / 梯度·优化 / Paris）。

## 4. 实测（4080 SUPER 32G，AWQ-INT4，K=64 paged，fp8 KV，eager）

| 档 | 首 token（≈2.6k token prompt） |
|---|---|
| W4A16（`AwqG32`） | **28.06 s** |
| W4A8（`AwqG32A8`） | **23.16 s**（−17.5%，≈ +21% prefill） |

decode 不变（A8 只在前填生效，见 §5）；三 prompt × 24 token 合计 24.6–25.4 s
（两档同量级，decode 主导）。

## 5. 边界（为什么 decode 不切 A8）

decode 的 M=1 是**权重带宽**形态：4 bit 权重已经最小，把激活压成 int8 不省任何
流量，反而多一发量化核（dense W4A8 的实测结论：decode −12.4% 全在量化核）。
所以 `expert_waves`（t==1 / 单波）继续走 W4A16 GEMV，只有两波前填（`t ≥ 2`）用 A8。
K=E 全驻留档的 `expert_waves` 同样**回落 A16**（首版范围；要全档 A8 再扩）。

## 6. 顺带修掉的两个真 bug（合并带来的）

1. **indexer 打分 D<32 会核内死循环**：`nwarp = blockDim.x >> 5`，核契约
   `blockDim == D` ⇒ D=16 时 `nwarp=0`、`g += 0` 永不退出（`paged_e2e` 用 D=16
   的合成几何当场挂死 11 分钟，GPU 100%）。现在 driver 在发射前**响亮拒**
   `D < 32`；`paged_e2e` 的 `IDX_DIM` 改 32。
2. **`G_max` 的 2 的幂门是位序方案残留**：现行 top-k 是并行名次（O(vis²)），
   任意 `G_max` 合法。撤门后 `gmax_for_ctx` 继续精确 `ceil(ctx/compress)`
   （不做向上取整 ⇒ 不压缩上下文上限，23k token 档保住）；`paged_e2e` 用回
   非 2 的幂的 `GMAX=24`（正好把"任意值合法"钉住）。

## 7. 未做

- K=E（全驻留）前填的 A8 臂；decode 的 int8 GEMV（无收益，暂不做）。
- 两波 A8 的 `bounds` 是否可再省一发量化（`act` 与 gate/up 共用 a_scale 条件）。
- 3090（sm86）上的 A8 实测：sdpa 面同核，int8 张量核在 Ampere 是 f16 的 2×，
  预期同向；未跑（本轮 4080 更贴近"40 系 = W4A8"的部署目标）。
