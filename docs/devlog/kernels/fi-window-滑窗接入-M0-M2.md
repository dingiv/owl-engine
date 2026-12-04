# FI 滑窗接入（M0 ABI/变体位/探针 → M1 prefill → M2 decode）—— 立案与结案

> 2026-12-03 晚。上游任务 = 交接卷
> `roadmap.local/2026-12-03-交接-FlashInfer-decode-接入.md` 的 M0：
> **在动服务之前**，先把「FI 的 window 到底怎么生效」用核级探针钉死。
>
> 结论：**探针立项即抓到一处会静默错值的真缺口**（滑窗模板位没编进变体），
> 修后 15 例全绿；同时量到滑窗在长 ctx 上是 **~200×** 的收益面。

---

## 1. 本轮改了什么（服务行为不变）

| 面 | 改动 |
|---|---|
| C++ 适配器 | `owl_fi_attention_common.h`：`owl_fi_run_impl(..., int32_t window_left, ...)`，写入 `params.window_left`（此前硬编码 `-1`） |
| plan 三入口 | `owl_fi_prefill_plan` / `plan2` / `plan_fp8mma` 加 `window_left`，透传给 `PrefillPlanWorkspaceSize` 与 `PrefillPlan`（上游这两个函数本来就收） |
| run 三入口 | `run` / `run_fp8kv` / `run_fp8mma` 加 `window_left` |
| 变体位 | `OwlFiAttention = DefaultAttention<false, **true**, false, false>`（见 §3） |
| Rust 线格式 | 三个 `KernelSpec::PARAMS` 追加 `sz window_left`；`client::flashinfer::PARSE_SLOTS` 同名追加；`fi_sig::SIG` 18→19 槽；`ops::mod` 槽序锁三处同步 |
| plan 键 | `PlanKey` 加 `window_left`；`plan_key(...)` / `ensure_plan` / `run_plan_sync` 全链同源 |
| plan_sync 槽 | `[O, t, ctx_total, hq, hkv, hd, page, **window_left**, b, seq0..7]` |
| 契约 | `FiPlanSpec.window_left: i32`；`fi_plan_spec(t, ctx, window)` / `fi_plan_spec_batch(seqs, window)` |
| 模型节点 | `FiCoreGeom.window_left` + `fi_core_node` 末尾槽；`window_left_of(window)` 唯一转换点（0→−1，否则 `window−1`） |
| 服务现状 | 所有调用点暂传 `-1`（M1 才放行滑窗层；Qwen 全窗档不变） |

**为什么 `window_left = window − 1`**：上游语义是「可见 token 数 − 1」——
`DefaultAttention` 的掩码条件是
`kv_idx + qo_len + window_left >= kv_len + qo_idx`，展开即
`kv_idx >= pos − window_left`，`window_left = 511` 时恰好保留含当前 token 的 512 个。

---

## 2. 发现：只设 `params.window_left` 是**假绿**（T=1 对、T=512 错）

首版探针（仅 ABI 透传）结果：

```text
t1  × ctx {512,513,544,1024,1025,1536,4096}  max|Δ| ≈ 1e-5     ← 全绿
t512 × ctx {1024,1536}                       max|Δ| ≈ 6.1e-3   ← rel_rms 0.12
```

根因不在 plan、也不在掩码公式，而在**变体实例化**：

```cpp
// 旧
using OwlFiAttention = DefaultAttention<false, false, false, false>;
//                                              ^^^^^ use_sliding_window = false
```

- 核内的 `kv_start_idx` 读的是 `variant.window_left`（**与模板位无关**）⇒
  chunk 起点右移到窗口起点。对 `T=1`，每个 tile 只有一行，
  起点右移后整段都在窗口内 ⇒ **数值恰好正确**；
- 逐行掩码 `logits_mask` 里的滑窗条件被 `if constexpr (use_sliding_window)`
  整段裁掉 ⇒ 同一 q tile 里**后排行**会看到窗口外 token。
  `T=512` 时一个 tile 覆盖多行，立刻显形（rel_rms 0.12 = 整段偏，不是个别行）。

> 这是 E16（SWA decode 分区重叠）的同族病：**行级掩码的"部分正确"**。
> 单行档（decode）永远测不出来。

## 3. 修法：滑窗模板位**恒开**

```cpp
using OwlFiAttention = DefaultAttention<false, true, false, false>;
```

理由（上游构造器自己给了）：

```cpp
window_left = (params.window_left >= 0) ? params.window_left : kv_len;
```

`params.window_left = -1`（关窗）⇒ `window_left = kv_len` ⇒ 掩码条件退化为
`kv_idx >= qo_idx − qo_len`（对 `qo_idx < qo_len` **恒真**）⇒ **关窗档逐值不变**。
不需要第二套实例化（ptxas 成本零增），也不需要运行时分支。

回归：`fi_prefill_probe` 的 fp8 档（`FI_PF_ONLY=3072`，T=1/8/54/128）全绿，
`max|Δ| 0.023~0.028 / cos ≥ 0.99996`（与历史同档）。

---

## 4. 新探针：`crates/kernels/tests/fi_window_probe.rs`

与 `fi_prefill_probe` 的差别（这是它存在的理由）：

| 面 | `fi_prefill_probe` | `fi_window_probe` |
|---|---|---|
| 窗口 | 恒 `-1` | `window ∈ {512, 0}`，`window_left = 511/-1` |
| 页表 | 线性 `0..nb` | **逻辑环** `i % ring`（生产 SWA 池同构，页号别名） |
| 池 | nb 页 | `ring = ceil((window+T)/page)+2` 页（32k/128k 只占 34 页） |
| host 参考 | 全前缀因果 | 逐行窗口 `[max(0,pos+1−window), pos]` + 环页映射 |
| 边界 | — | `ctx=513`（lo=1）、`ctx=544`（页边界）、`ctx=1024`（对齐） |

用例 15 条：`t1×{512,513,544,1024,1025,1536,4096}`、`t512×{1024,1536}`、
`t1×1025 w0` 对照、`t512×32k`、`t1024×32k`（生产 chunk）、`t512×128k` +
两条全窗时长对照（host 关）。三种 plan 形态各跑一遍：
`FI_SPLIT_KV` 默开、`=0`、`FI_CUDA_GRAPH=1`（图档瓦 + 尾 CTA 掩码）。

### 实测（4080 SUPER / sm89 / f16 池 / hq16·hkv4·hd256·page32）

```text
窗口档（全部 max|Δ| ≤ 1.3e-5，门 1e-2）
  t=1    × ctx 512…4096        0.012 ms/层
  t=512  × ctx 1024/1536       0.069 ms/层
  t=512  × ctx 32k             0.070 ms/层
  t=512  × ctx 128k            0.069 ms/层   ← 与 ctx 无关（环只有 34 页）
  t=1024 × ctx 32k（生产chunk） 0.122 ms/层

全窗对照（同 T=512，只量时间）
  ctx 32k                      3.75 ms/层
  ctx 128k                    15.04 ms/层   ⇒ 窗口档 ≈ 218×
```

---

## 5. 对 M1/M2 的直接结论

1. **window 必须同时进 plan 与 run**（两者不同源 = 瓦片数/merge 表与核内
   `kv_start_idx` 打架）。plan 键已加 `window_left`，两种窗口不会互吃表。
2. **页表用位型环表**：`bt_swa` 是 F32 **数值**表，FI 的 `indices` 是 U32
   **位型**表 —— 不能别名内存；需要 `write_bt` 同步写一份 `i % swa_pages`
   的位型块（单源公式）。
3. **关窗档零成本**：滑窗模板恒开不会改变全窗数值，Qwen 档无需特殊处理。
4. **decode 图（M2）需要第二 `int_ws`**：plan 表按窗口分两套；`float_ws`
   可共用（顺序发射，偏移不冲突），只多 32 MiB。窗口 class 可由
   `window_left >= 0` 直接判定，不必新增 ABI 参数。
5. **M1 只差**：逐层选择（`FiPrefillCtx.indices_swa`）+ 放行
   `plan_prefill` 的 `self.window == 0` 门 + 引擎侧环表写入。

## 6. 未决 / 留给下一卷

- 探针的 host 模型与 FI **同源**（都按 `window_left = window−1`）；真实
  HF `sliding_window=512` 的差一语义仍要用 8k id 级对拍确认（M1 验收里）。
- 掩码模板恒开的固定成本未单测（多一次比较/元素）；在 M1 的 std 里看
  prefill 是否掉出噪声带（基线 5383 t/s）。
- `FI_CUDA_GRAPH=1` 下的滑窗 plan 形状已过数值门，但图捕获回放
  （`fi_graph_replay_probe` 的窗口版）未做 —— M2 的活。


---

# M1（同日）—— prefill 滑窗层接 FI：落地与验收

## 7. 改了什么

| 面 | 改动 |
|---|---|
| 池/表 | `FiTableBlocks.ring: Option<Bytes>`：boot 期按 `i % swa_pages` **写死**的 U32 位型环表（与 `bt_swa` 同式但**不同编码**，不能别名内存）；`StatePool::fi_ring_leaf()` |
| 契约 | `FiPrefillCtx.indices_swa: Option<&TensorOps>`（eager prefill 两处构造点接上；图内两处 `None` + 注释） |
| 模型 | `paged_prefill_fi_output`：`self.window > 0` 取 `indices_swa`，**缺 = 毒化**（不静默用物理页链）；`plan_prefill` 去掉 `self.window == 0` 门 |
| 槽位 | `window_left` 从 `sz`(U64) 改 **`i32` 槽**（首次起服实测：模型 `arg_i32` 与 `Param::sz` 打架 = 声明期 panic；C ABI 本就是 `int32`，i32 槽免回绕） |

## 8. 验收（Spark-X2.6-4B / 4080 / 生产档 8138）

```text
8k id 级（9036 tok，prefix_cache=false，drive_owl+oracle_hf+diff_steps）
  1st_diff = None · 每步 16/16 候选对齐 · pre_maxΔ = 0.086 · @s0Δ = −0.021
  逐步 maxΔ 0.023 ~ 0.086        （门 ≤0.15；v2 基线 0.023~0.133）

短上下文   'The capital of Anhui Province is' → 'Hefei'
32k needle 冷 4.2s RETRIEVED；同 prompt 第二轮 cached=32032 / 0.3s RETRIEVED

std（5 点 × 3 轮，llm_speedtest）
  prefill avg 8697 t/s（min 6473 / max 9790）
  decode  avg 61.1 t/s（min 59.5 / max 62.1）
  TTFT@8k  853 ms
```

对照上一份基线（同档、M0 前二进制）：

```text
prefill  5383 → 8697  (+61.6%)
TTFT@8k  1510 → 853 ms (−43%)
decode   60.7 → 61.1  (噪声带内;M1 不动 decode)
```

机理：27/36 个滑窗层从 native chunked（T×window 的逐块扫描）换成 FI FA2
（张量核 + 窗口收缩瓦片）；核级单层实测 T=1024×32k 0.122 ms，全窗对照 7.5 ms。

## 9. M1 的坑与判据（留给 M2）

1. **环表是位型表**：`bt_swa`（F32 数值）与 FI `indices`（U32 位型）字节不同；
   复用内存 = 页号被当浮点解释（首字节就错）。本仓在 boot 期单写一份，零每步税。
2. **`window_left` 用 i32 槽**：sz 槽会把 −1 变成 0xFFFF…FF，解析回绕一次；
   C ABI 是 `int32_t`，i32 槽是唯一编码。
3. **图内路径暂 `indices_swa = None`**：M2 的 decode 图要补槽；现状下
   图 + 滑窗层会**毒化**（响亮），不会静默跑错。
4. **环容量约束**：`swa_pages × page ≥ window + prefill_chunk`（Spark 53×32=1696
   ≥ 512+1024）。改 `prefill_chunk` 时必须同步核 `swa_pages`（池计划已按此式派生）。
5. **Qwen 回归**：本二进制未跑 Qwen e2e（3080 对被他档占满）；同门证据 =
   `fi_prefill_probe` fp8 档（window=−1）全绿 + 变体位论证（关窗时掩码条件恒真）。


---

# M2（同日）—— decode 走 FI：图档 + 全层（含滑窗）落地

## 10. 两刀

**M2a（全窗层，9/36）**：放开 FI decode 的池门（f16/fp8）+ `graphs=auto`
不再因 f16 降级（`resolve.rs` 旧理由"FI 图需 fp8 池"已被 M0 的 `plan2` 证伪）；
配置 `graphs=auto + decode_arm=fi + fi_plan=baked + fi_cuda_graph=true`。
滑窗层暂留 v2（`self.window == 0`）。

**M2b（滑窗层，27/36）**：

| 面 | 改动 |
|---|---|
| FI runtime | 第二套 `int_ws_win`（window class；懒分配，捕获窗内未预留 = 响亮拒），`activate` 按 `key.window_left` 选表 |
| plan_sync | 引擎 decode 每步**两发**：全窗（`-1`）与滑窗（`511`）；同一 `float_ws`（流内串行、偏移不冲突） |
| 图 | `graph_fleet` 把 boot 期写死的环表按块地址烘进 `FiPrefillCtx.indices_swa`（静态内容，零图输入、零每步抖动） |
| 模型 | decode arm 去 `window==0` 门；`window_left_of(self.window)`；滑窗层取 `indices_swa`（缺=毒化） |

启动自证：`现役臂: prefill=FI | decode=fi(图内FI) | kv=f16`；
`臂事实 fi=72`（36 层 × warmup/capture 两遍）。

## 11. 验收（同档）

```text
8k id 级（9036 tok，全 36 层 FI prefill + FI decode）
  1st_diff = None · 每步 16/16 · pre_maxΔ 0.086 · @s0Δ −0.021
  逐步 maxΔ 0.031 ~ 0.086（门 ≤0.15）

32k needle  冷 4.2s RETRIEVED · 复跑 cached=32032 / 0.3s RETRIEVED
稳定性      1500 token 连续生成 21.0s（71.6 t/s）零错误零 WARN（除 SWA 前缀提示）

std（5 点×3 轮）
  prefill avg 8678 t/s（与 M1 持平）
  decode  avg 68.4 t/s（min 66.9 / max 69.4）；8192 档 67.5
  TTFT    342 ms 均值；TTFT@8k 855 ms
```

三档对照（同一 profile）：

```text
                    decode avg   8192 档
  v2（M1）             61.1        59.9
  FI 9 全窗层（M2a）    61.7        60.3
  FI 36 层（M2b）       68.4        67.5   ← +11.9% / +12.7%
```

## 12. M2 的坑

1. **plan_sync 也是算子**：加了 `window_left` 槽后必须同步 `ops::flashinfer::FiPlanSync`
   的 PARAMS 与槽序锁 —— 否则开图即报 `args 期望槽数 = 16 实得 17`（首跑踩实）。
2. **第二 int_ws 必须懒分配 + 捕获取拒**：图捕获窗内 `cudaMalloc` 非法；
   图档 warmup（eager）负责把滑窗 plan 与 workspace 都跑出来。
3. **环表进图用静态块**：不必新增图输入槽（`bt_swa` 每步重写的做法只对 native
   核必要；FI 的环表内容与运行期无关）。
4. **两发 sync 的顺序无关**：两套 int_ws 互不覆盖；同一 float_ws 的 partial
   偏移由各自 plan 决定，流内串行 ⇒ 不冲突。
5. **decode 臂的池门**已是 f16/fp8（int8 走自有核）；`boot_arm_check` 同步放宽。
