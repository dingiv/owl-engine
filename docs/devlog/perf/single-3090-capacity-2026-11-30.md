# 单张 3090 Ti 24G：IQ3 / AWQ-INT4 容量与 KVMem 实测（2026-11-30）

> 目标：在 **单张 3090 Ti 24G** 上，保持 **DFlash2 d7 投机解码** 与 **视觉塔**，
> 测三条路径的真实上下文容量与速度：
>
> 1. GGUF IQ3_S，无 KVMem，容量拉满；
> 2. AWQ-INT4 W4A8 + KVMem，逻辑 262k；
> 3. GGUF IQ3_S + KVMem，逻辑 262k。
>
> 机器：GPU1 = RTX 3090 Ti 24G（空闲，无其他推理进程）。
> 所有测试档均为 ignored 的 `profiles/.local/*.local.toml`，未改引擎代码。

---

## 1. 结论先行

| 档 | 逻辑 `max_context_length` | 物理 KV 池 | 超卖 | 最大长请求 | 长请求 prefill | 8k prefill / decode | 8k AL |
|---|---:|---:|---:|---:|---:|---:|---:|
| **IQ3，无 KVMem** | **249,888** | 249,888 tok / 7,809 MiB | 1.00× | **249,821 tok** | **778.5 t/s** / 321.5s | **1,480.7 / 134.0 t/s** | 7.23 |
| **AWQ-INT4 + KVMem** | **262,144** | **62,624 tok / 1,956 MiB** | **4.19×** | **261,866 tok** | **1,422.4 t/s** / 184.6s | **1,829.0 / 122.6 t/s** | 4.29 |
| **IQ3 + KVMem** | **262,144** | **240,000 tok / 7,500 MiB** | **1.09×** | **261,866 tok** | **734.7 t/s** / 357.1s | **1,419.4 / 134.2 t/s** | 7.08 |

补充：

- 三档的 249k/262k 长请求都答对了 **50% 处针 + 末尾针**：
  `BLUEBIRD-42 REDFOX-77`。
- 三档的视觉塔都实测通过：`bird.png` → `企鹅`；DFlash 均实际走 `d7`。
- 长请求的 decode tps 只有 11 个输出 token，**不是稳态 decode 口径**；
  稳态口径看 8k 行（256 tok，`ignore_eos`）。
- IQ3 无 KVMem 的 `[ctx-max]` 理论行写 `≈278,574 tok`，但自动池还扣
  **896 MiB prefill 瞬态**，真实可 boot 上限是 **249,902 tok**；页对齐取
  `249,888`。这是本次最重要的容量边界。

---

## 2. 三个档的具体配置

### 2.1 IQ3 无 KVMem（真实上限 249,888）

```text
profiles/.local/cap-iq3-249k-dflash.local.toml
  model   = UD-IQ3_S
  kv      = fp8 e4m3
  spec    = DFlash2 d7, lookup=true
  vision  = mmproj-F16
  ctx     = 249888
  chunk   = 2048
  gdn snap= 1 slot
  capture_slab_mb = 80
```

boot 读数：

```text
[ctx-max] 预算 cap=278606 tok ⇒ 本档最大 ctx ≈ 278574 tok
当前 max_context_length=249888 (90%) ⇒ 池 249888 tok / 7809 MiB
```

但把 `max_context_length` 设 262144 时 boot 拒绝：

```text
[store] 自动池装不下单请求:
max_context_length=262144 > cap−瞬态=249902
(cap=278574 / 瞬态 896 MiB = 28672 tok)
```

⇒ **24G / IQ3 / 无 KVMem 的真实容量 = 约 249.9k**。

### 2.2 AWQ-INT4 + KVMem（逻辑 262k，物理 62.6k）

```text
profiles/.local/cap-awq-kvmem-262k-dflash.local.toml
  model   = cyankiwi AWQ-INT4, w4a8
  kv      = fp8 e4m3
  spec    = DFlash2 d7
  vision  = ON, image_evict=true
  ctx     = 262144
  kvmem   = select_decode + select_partial + index + pool_overcommit
  ws      = 4096
  host    = 10240 MiB
  chunk   = 2048
  gdn     = 2 slots
```

boot 读数：

```text
[vram-gov] cap=91390 tok, budget=2.79G, live=17.63G
[pool] 超卖档: 262144 > ctx_max=91358
       ⇒ 设备池 = 62686 tok (超卖 4.18×)
[ctx-max] 池 62688 tok / 1959 MiB + 草稿池 80 MiB
```

这是真正“小物理池扛长逻辑上下文”的档：262k 逻辑上下文只有 62.6k 物理 KV，
其余块下沉宿主；实测 262k 请求共下沉 **7181 个块**。

### 2.3 IQ3 + KVMem（逻辑 262k，物理 240k）

```text
profiles/.local/cap-iq3-kvmem-262k-dflash.local.toml
  model   = UD-IQ3_S
  kv      = fp8 e4m3
  spec    = DFlash2 d7
  vision  = ON
  ctx     = 262144
  kvmem   = select_decode + select_partial + index + pool_overcommit
  ws      = 4096
  host    = 10240 MiB
  chunk   = 2048
  gdn     = 1 slot
  reserve = 1024 MiB
  capture_slab_mb = 80
```

boot 读数：

```text
[vram-gov] cap=268686 tok, budget=8.20G, live=11.78G
[pool] 超卖档: 262144 > ctx_max=268654
       ⇒ 设备池 = 239982 tok (超卖 1.09×)
[ctx-max] 池 240000 tok / 7500 MiB + 草稿池 80 MiB
```

**踩坑与修正**：

- 第一版 `workspace_per_req=8192`、`reserve=512`、`gdn=2 slots`：
  262k 长请求在 prefill 末段 OOM：
  `alloc 120.0MiB owl_concat_rows_f16`，驱动 free 仅 32MiB。
- 改为 `workspace=4096`、`reserve=1024`、`gdn=1 slot` 后通过。
- IQ3 KVMem 必须 `capture_slab_mb=80`；固定 64MiB 档在
  `owl_mmq2_q5k_j16` 处捕获失败（峰值 67.1MiB）。
- 结果：262k 逻辑上下文下物理池 240k，超卖只有 **1.09×**；
  IQ3 在 24G 上本来就能几乎稠密装下 262k，KVMem 的收益远小于 AWQ 档。

---

## 3. 262k 长请求实测

测试方法：

- 生成约 1.43MB 文本，`/tokenize mode=chat` 对齐 token 数；
- 50% 处插入 `中段标记：BLUEBIRD-42`，末尾插入 `末尾标记：REDFOX-77`；
- 问题是“按顺序回答两个标记”；
- `max_tokens=32`，`reasoning_effort=none`，非流式；
- 所有档都保留 DFlash2 d7 与视觉塔。

| 档 | prompt tokens | wall | TTFT | prefill t/s | decode t/s（11 tok） | AL | 答案 |
|---|---:|---:|---:|---:|---:|---:|---|
| IQ3 无 KVMem | 249,821 | 321.5s | 321.2s | **778.5** | 38.0 | 5.00 | ✅ 两针 |
| AWQ + KVMem | 261,866 | 184.6s | 184.4s | **1,422.4** | 77.5 | 5.00 | ✅ 两针 |
| IQ3 + KVMem | 261,866 | 357.1s | 356.8s | **734.7** | 43.9 | 3.33 | ✅ 两针 |

解读：

- **AWQ 的 262k 长 prefill 反而最快**：W4A8/Marlin 的 prefill 吞吐高于
  IQ3_S 的 MMQ2；即使物理池只有 62.6k，选择层 + 宿主下沉也只付出
  约 35s 的选择/换页成本。
- IQ3 KVMem 比 IQ3 无 KVMem 慢约 10%（734.7 vs 778.5），
  因为 262k 时它物理池 240k，几乎稠密，仍要付 KVMem 选择层开销。
- 两针都答对说明：AWQ 的 `ws=4096` 选择层在这次合成样本上确实召回了
  50% 处的中段针；但这只是单样本，**不等于 262k 全文通读质量**。

---

## 4. 8k 稳态口径

统一测速工具：

```bash
cd packages/llm_speedtest
uv run cli --api-url http://127.0.0.1:8137/v1/chat/completions \
  --model <name> --lengths 8192 --output-length 256 --rounds 1 \
  --ignore-eos --temperature 0 --top-p 1 --timeout 180000
```

| 档 | prefill t/s | decode t/s | TTFT | AL | 说明 |
|---|---:|---:|---:|---:|---|
| IQ3 无 KVMem | 1,480.7 | **134.0** | 5.53s | **7.23** | 纯稠密 8k |
| AWQ + KVMem | **1,829.0** | 122.6 | **4.48s** | 4.29 | W4A8 prefill 最强 |
| IQ3 + KVMem | 1,419.4 | **134.2** | 5.77s | 7.08 | 8k 未超池，KVMem 开销小 |

结论：

- 8k 短上下文，IQ3 的 decode 与 AWQ 接近（134 vs 123），
  但 AWQ 的 prefill 高约 24%；
- IQ3 KVMem 在 8k 时物理池远未超卖，decode 与无 KVMem 基本持平；
- **KVMem 的代价主要在 262k 超池后的选择/换页，而非常温 8k。**

---

## 5. 视觉与投机冒烟

三档均发同一张 `assets/images/bird.png`，问题“是什么动物？只回答一个中文词”：

```text
IQ3 无 KVMem  → 企鹅
AWQ + KVMem   → 企鹅
IQ3 + KVMem   → 企鹅
```

三档 boot 均打印 `spec=depth7(Auto)`，长请求 metrics 有
`spec.depth.d7` / `spec.rounds` / `spec.accepted`，说明 DFlash2 真实参与了
这些请求，而不是被静默关掉。

---

## 6. 边界与未决

1. **“容量”有两个口径**：`max_context_length` 是逻辑上限；
   `[ctx-max]` 是预算理论值；实际可 boot 还要扣 prefill 瞬态。
   IQ3 无 KVMem 就是典型：理论 278k，真实 249.9k。
2. **AWQ 262k 依赖 4.19× 超卖**：物理池 62.6k，长文质量取决于
   `workspace_per_req` 与选择层；本次两针通过，但需要多针/多文档矩阵
   才能给质量结论。
3. **IQ3 262k + KVMem 的物理池 240k**，超卖仅 1.09×；如果目标是
   “让 IQ3 也能超卖”，应把逻辑上下文压到 128k/196k，或把
   `workspace` 降到 2048/4096 并接受覆盖下降。
4. 长请求 decode 只有 11 token，不能当稳态 decode；稳态看 8k 表。
5. 本轮没有跑并发（`max_concurrency=1`）、多轮前缀复用、图像删除回归；
   这些是下一轮能力测试的独立维度。

---

## 7. 复现命令

```bash
cd packages/owl

# 预检
./target/release/server -p profiles/.local/cap-iq3-249k-dflash.local.toml --check
./target/release/server -p profiles/.local/cap-awq-kvmem-262k-dflash.local.toml --check
./target/release/server -p profiles/.local/cap-iq3-kvmem-262k-dflash.local.toml --check

# 起机（一次只起一个，端口 8137）
./target/release/server -p profiles/.local/cap-awq-kvmem-262k-dflash.local.toml \
  --log-level info
```

日志关键行：

```text
[ctx-max]
[vram-gov]
[pool] 超卖档
[turn-ws]
slab 总账
```

停止：按 PID `kill -TERM`，不要 `pkill -f`。
