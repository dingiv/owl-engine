# agent 追问 TTFT：小尾巴不再切成 32+10（2026-11-26）

> 现场：双 3080 20G / TP2 / 27B AWQ-W4A8 / INT8 KV / DFlash2 d7 / 8135  
> 运行姿态：`runtime.max_concurrency=1`（`max_batch=1`，关闭双请求并发合批）

## 1. 症状

同会话连续追问，每轮只追加几十 token，但 client TTFT 仍在 **338–446ms**：

```text
42 tok 追加：TTFT 338ms，prefill 324ms
54 tok 追加：TTFT 446ms，prefill 353ms
```

缓存命中本身正常（`cached 97–98%`），不是前缀失效；问题在**新增小尾巴的
prefill 被切成了两块**。

## 2. 根因

`page = 32`。42 tok 小尾巴在 `prefill_step_chunk_msg` 里被：

1. 页对齐切到最后一个整页边界：`32 + 10`；
2. 旧的“尾块守护页”`prompt_end - page` 再从里面强切一刀。

每个 prefill chunk 有 ~130–140ms 固定税（host 发射/表上传/解释器），
两块就是 260–320ms，成为 TTFT 主项。

尾块守护页是 2026-11-13“小尾巴省一块”时代的配套：当时小尾巴**不做页对齐**，
所以需要 `prompt_end - page` 强制留一个快照。2026-11-15 已改成“每请求
页对齐”，页对齐本身就在 `prompt_end` 拍快照，旧守护页变成重复强切。

## 3. 修法

`crates/engine/src/sched/scheduler.rs`：

```rust
const SMALL_TAIL_ALIGN_SKIP_PAGES: usize = 4;
```

- 已有前缀（`fed > 0`）且追加 **≤ 4 页（128 tok）**：
  - 跳过页对齐，不为 `prompt_end` 再切一个 <page 残块；
  - 本轮不拍尾快照，下一轮从旧页边界复用，最多重算 128 tok；
- 追加 > 4 页：仍按 2026-11-15 规则切到 `prompt_end`，累计尾巴有界；
- 可删图硬锚点（`evict_snaps`）不受影响，仍在锚点强切。

`crates/engine/src/running.rs`：

- 不再把 `prompt_end - page` 写进 `evict_snaps`；
- 页对齐负责 `prompt_end` 快照；有界小尾巴跳过对齐时也不强切。

## 4. 实测（同会话，1 tok 回答，think=false）

| 轮 | 新增 tok | cached | TTFT | prefill |
|---:|---:|---:|---:|---:|
| 2 | 33 | 3040 | **149ms** | 142ms |
| 3 | 53 | 3040 | **154ms** | 146ms |
| 4 | 73 | 3040 | **156ms** | 148ms |
| 5 | 93 | 3040 | **153ms** | 145ms |
| 6 | 113 | 3040 | **153ms** | 145ms |
| 7 | 141 | 3040 | 294ms | 281ms |
| 8 | 33 | 3168 | **150ms** | 142ms |
| 9 | 53 | 3168 | **155ms** | 146ms |
| 10 | 74 | 3168 | **154ms** | 145ms |

关键点：

- ≤128 tok 追加：**一块** prefill，TTFT 约 150ms（旧 338–446ms）；
- 第 7 轮 141 tok 超过 4 页，恢复页对齐并拍快照，TTFT 294ms；
- 第 8 轮 cached 从 3040 跳到 3168，后续继续 150ms，证明累计尾巴有界，
  没有“缓存倒退到 1 块”。

## 5. 保留的边界

- `max_concurrency=1` 关闭双请求合批，但**长请求会队头阻塞**短追问：
  实测外部 117k/123k 请求运行时，后面的小追问 TTFT 会被排队拉到数十秒；
  这是串行姿态的代价，不是本刀引入。
- **生成段长尾仍有未结项**：小尾巴优化只解决“新增 token 被切两块”。
  长生成段下一轮重算另有三类问题：turn 末 cursor 快照可能把 state@fed
  存到旧边界键（会错答案）；spec 满接受轮不拍页边界快照；以及
  `enable_thinking=false` 时空 think block / 工具调用重渲染的模板接缝。
  详细的 seam CSV 证据、优先级和修法见：
  `roadmap.local/26-11-26-长生成段TTFT接缝-交接.md`。
- 单块 prefill 固定税仍约 140ms；要再降到 <100ms 需要小 chunk 图 /
  attention split-K，见 `2026-11-13-ttft-prefill-handoff.md` §5。

## 6. 启动与验证

```bash
cd packages/owl
./target/release/server -p profiles/qwen38_27b-3080_tp2.toml \
  --set runtime.max_concurrency=1 --log-level info
```

单测：

```bash
cargo test -p owl-engine --lib prefill_tail_merge_tests -- --test-threads=1
# 6 passed
```

现场：8135 `max_batch=1`，`/debug/vram` 的 `batch.max_batch=1`。

本次还发现旧的跨重启盘池会命中 `身份未登记:块 … 不在宿主层`（盘逐出后树
条目仍留在 Host 层），故 8135 改用空盘池
`.local/owl-disk-pool-3080-ttft-clean*`；旧 21G 盘池保留未删。

## 7. 二刀：cursor 正确性 + 满接受页快照 + turn 末布局保护（2026-11-26）

### 7.1 cursor 补拍硬判

`capture_snap_at_cursor` 只在 `chain.blocks() * page == act.fed` 时才允许拍。
旧逻辑在 spec 满接受轮链游标落后时，会把 `state@fed` 存到旧页边界键上；
下一轮恢复出错误的 GDN 态（实测输出跑偏）。现在宁可跳过尾快照，也不静默错值。

`turn_end` 的 `complete` / `abort` 也在外层先判 `at == fed`：

- 相等：正常补拍 Tail；
- 不等且 `act.last_snap_at == at`：只把**已存在的**最近生成段快照重新分类为
  Tail，不重拍；
- 其余：跳过，避免把无效 offset 塞进布局并触发无谓的
  `reconcile_active_snap_layout`（可能淘汰已有合法快照）。

新增计数器：`snap.capture.complete_skip` / `complete_promote` /
`abort_skip` / `abort_promote`。

### 7.2 满接受页边界快照

`spec.rs::execute_spec_round` 的 `m == depth` 分支补拍本轮跨过的页边界：

- `b == pos+depth+1`：当前态就是 `state@b`，直接拍；
- `b < pos+depth+1`：`spec_fold_to(b-pos)` 拍边界，再
  `spec_fold_to(depth+1)` 回到满接受态。

`fold` 图本来就按 `m=depth`（`m1=depth+1`）捕获；本次把三处
`rows > depth` 的守卫放宽到 `depth+1`（`spec_fold_to` / `fold_step_eager` /
`GraphFleet::fold_mut`），形状与 verify 记录一致。

### 7.3 验证

- `depth=1` 受控 A/B（同 prompt、同 seed、空池）：
  snap8 vs snap0 生成 token **逐位相同**；本轮出现 3 次
  `spec.bnd.full`、其中 1 次走 `b<fed` 的 fold 分支。
- 3080 / 400-token thinking 故事后追问：
  `cached=480/554`，TTFT **216ms**，输出 `OK`。
- 3090 同形：`cached=480/554`，TTFT **154ms**。
- `enable_thinking=false` 的 491-token 追问仍是 `cached=32/new=459`；
  这是客户端历史/空 think 重写造成的整段失配，不是 cursor 快照错值。
  真实 agent 的 ~4k 重算同样来自历史重写（截图驱逐标记），engine 侧不做
  token 文本猜测。

### 7.4 运行现场

- **已删除 seam CSV 全局落盘**（`running.rs` / `turn_end.rs`）：每请求写
  `/tmp/owl-seam-*` 不符合仓库 clean code，且把文件 I/O 放进 turn 热路径。
  观测口径统一回 `owl_shared::log_*` + `/debug/metrics`（已有 `spec.bnd.*`、
  `snap.capture.*`、`prefill.*` 等）；需要 token 级取证时走显式 probe，不在
  主路径无条件写文件。
- 8135 进程改名为 `target/release/owl-server-8135`：另一个 worktree 的
  8140 任务会执行 `pkill -x server`，旧进程名会被误杀。
- 启动姿态：`max_concurrency=1`、空盘池
  `.local/owl-disk-pool-3080-ttft-clean5`、`max_batch=1`。

---

## 8. 第二轮：带图追加的 TTFT 归因与两处修复（2026-11-26 晚）

### 8.1 归因结论（70k + 1 张新图，3080 TP2）

`[chat] prefill` 的“其它 251ms”不是准入/选择：

```text
start_one_committed  plan+chain        ~8ms
execute_begin        trim+restore+dev  ~1.5ms
非末块 boundary_sync（864 图块后）     ~183ms
dflash.drain（旧位置在首 token 前）     ~21ms
server 侧 tokenize + 图像预处理         ~120–230ms
```

`prefill.chunk` 的小块（56/96 tok）约 140–220ms，其中
`eval_ops_scoped_env` 占 99%（`tables/inputs/gdn` 合计 <4ms）；这是 27B
前向的每 chunk 固定成本，不是 host 表构造。图像块 448/864 tok 是长 ctx
注意力 + GEMM 的主战场。

### 8.2 服务面图像预处理：权重重复计算（已修）

`crates/models/src/vlm/preprocess.rs::resize_pil` 把
`weights(in_w, out_w)` 放在 `for y` 内层、`weights(in_h, out_h)` 放在
`for x` 内层 ⇒ 1280×720 图每趟重复计算 720/1280 次权重向量。
提到趟外后语义逐位不变（`bird_pixel_fingerprint` / `python` 对拍全绿）：

```text
单张新图预处理：240ms → 50ms
server handler：324ms → 170–205ms（4 图，3 张缓存命中）
```

### 8.3 DFlash2 草稿 encode 真正移出 TTFT（已修）

`execute_prefill` 旧代码在返回首 token 前 drain；注释说“已投递”，实际
服务面要等 drain 完才收到 Token。现在首 token 的 `TurnEvent` 先返回，
下一次 `pump` 调度前在 `RunningEngine::pump` 里 drain
（`dflash.drain` 21–26ms 不再进 TTFT）。decode/spec 前仍保证草稿 KV 就绪。

### 8.4 VLM 只拼必要行 + 单图直通（已落，收益依形状）

- `prepare_vlm_rank` 按 `[cached_start, prompt_end)` 与图像 run 的交集
  截取需要的 merged 行；已缓存图整张跳过。
- `VlmMergedCache::get` 返回 block；紧凑集合只有 1 张图时走
  `alloc + copy_block_at` 的 turn 域 D2D 拷贝，避免 `zeros + image_scatter`
  的 ~120ms `merge_eval`。
- 70k 合成里 prelude 仍跨到上一张图尾部 32 tok，所以 compact 常是 2 张，
  直通不总触发；收益在“尾巴恰好对齐图尾”的真实轮次更大。

### 8.5 实测（同一 70k 会话，max_tokens=1）

native 1280×720（880 image tok/张）：

```text
client TTFT ~1.45–1.57s
  server ~120–170ms
  VLM    ~370–400ms
  chunks ~160 + 380 + 155ms（另有图块后 sync ~183ms）
```

`--set vision.max_pixels=500000`（464 image tok/张）：

```text
滑窗 3 图、每轮 +1 新图：
  turn2 962–1063ms
  turn3 967–1134ms
  turn4 999–1117ms
  turn5 1004–1149ms
```

**0.5MP 方案已作废（用户裁决）**：模型在 native 下已经看不清小字，不能再
缩分辨率；该表只作历史实验记录。native 1280×704 是硬约束。

### 8.6 连续删图缓存掉档（已修）

合成滑窗（保留最近 3 张图，删最旧 1 张）曾出现：

```text
turn5 cached 71008 / 71608  TTFT ~1.0s
turn6 cached 57344 / 71608  TTFT ~9.5s
```

**根因不在 span 账，而在模板 `|trim` 的换行**：客户端删掉 image part 后，
该 content 只剩最后一个 text part，Qwen 模板对末段做 `|trim`，把
“tool 截图文本 + image part”形态里位于 image 之前的 `\n` 剪掉。下一轮
渲染结果在**删点之前**就少一个 token，`detect_text_delete_tagged` 在
`first_diff` 处直接放弃，leave-gap 退化成大段重算。

**两处修复（双保险）**：

1. 服务面 `ChatRequest::restore_removed_tool_image_newlines`
   - 渲染后对“已无 image part、文本含
     `Attached image(s) from tool result`”的 user content，在
     `body` 与 `<|im_end` 之间补回被 `|trim` 剪掉的 `\n`；
   - 普通文本 / 仍带图的 content 不碰。
2. 引擎 `restore_trimmed_prefix` 扩成**广义空白对齐**：
   - 允许 trim 缺口不在删点紧邻处（可在上一张图后的长文本里）；
   - 允许删点前 k 个空白 + 删点后 m 个空白（均 ≤8），其余前缀/后缀
     逐 token 一致才补回；
   - 新增“非紧邻删点”单测。

10 轮滑窗复测（同一 70k、0.5MP、每轮 +1 新图）：

```text
turn4 986ms cached 70944
turn5 992ms cached 71008
turn6 1018ms cached 71072
turn7 982ms cached 71136
turn8 981ms cached 71200
turn9 981ms cached 71264
turn10 983ms cached 71328
```

turn6 起缓存不再掉档，稳定 99%+；连续删图路径可用。

### 8.7 现场

```text
worktree: packages/owl-worktrees/ttft-image-evict
binary:   target/release/owl-server-8135
profile:  profiles/qwen38_27b-3080_tp2.toml
分辨率:   native 1280×704（未设 vision.max_pixels）
pool:     .local/owl-disk-pool-3080-ttft-clean43
log:      .local/owl-3080-peer-vlm.log
```

> 0.5MP 实验已作废：用户裁决必须保持原尺寸（模型已经看不清小字，
> 不能再缩）。上表的 0.5MP 数字只作历史记录，不再作为方案。

### 8.8 VLM 塔 peer 权威 + merged 广播（已落）

native 复测发现 `join2` 墙钟 ≈ rank0 的 266ms（rank1 170ms 已被藏住），
所以“rank0 算完拷给 rank1”不赚；真正关键路径是 **rank0 的 192ms tower**。
改为：

- peer（rank1）跑塔（实测 83ms）+ 维护图像缓存；
- rank0 不跑塔、不维护 VLM 图像缓存；
- peer merged `[N,D]` D2H→H2D 到 rank0；`VlmInputs` host 副本 clone；
- rank0 的 merged 块归 turn，prefill/chunk 表与原路径完全一致；
- TP1 无 peer 时仍走原 dev 路径。

native 10 轮滑窗（每轮 +1 图，1280×704）：

```text
turn2  1331ms
turn3  1383ms
turn4  1496ms
turn5  1476ms
turn6  1472ms
turn7  1452ms
turn8  1455ms
turn9  1440ms
turn10 2170ms（该轮 server handler 851ms，非引擎；引擎 prefill 1273ms）
```

引擎 `prefill` 从 ~1345ms 降到 ~1270ms，稳定省 ~70ms；turn10 的
2170ms 是服务面偶发（handler 851ms），不是 VLM 路径。

### 8.9 下一步

1. 小 chunk 固定税（prelude 64 / tail 24，单块 ~130–220ms）已确认在
   `eval_ops_scoped_env`；prefill 图已判“无收益/关闭”，不重开。
2. 下一刀优先 **server tokenize 前缀复用**（~50–80ms）与 **prelude/tail
   块结构**；图像 chunk + boundary sync（~560ms）最后再动。

### 8.10 prompt tokenize 前缀复用（已落）

文件：`crates/models/src/tokenizer.rs`、`crates/engine/src/running.rs`。

- `Tokenizer` 内置单条 `PrefixCache`（上一份 prompt 的 ids + 字节 offset）；
- 新 prompt 与上一份公共前缀 ≥4KiB 时，切点只落在**换行后 / 空白前**，
  并对齐上一份 token offset；
- 复用前缀 ids，只 encode 新增后缀；offset 平移后写回缓存；
- `probes.debug=true` 时额外全量 encode 对拍，不一致回退全量并 ERROR。
  6 轮 native 验证档未出现对拍失败。

native 10 轮滑窗（1280×704）：

```text
turn2  1284ms
turn3  1318ms
turn4  1378ms
turn5  1405ms
turn6  1381ms
turn7  1350ms
turn8  1353ms
turn9  1353ms
turn10 1477ms
```

server handler 从 ~140ms 降到 ~101ms；engine prefill ~1220ms。
下一刀只剩小 chunk 固定税与图像 chunk/sync。

### 8.11 小 chunk 结构：快改已到边界

native 单轮（turn10，image-end 对齐后）：

```text
prelude 64 tok   ~143ms
image   880 tok  ~353ms
tail    24 tok   ~136ms
```

`pf-sub` 已证 tables/inputs/gdn <4ms，成本在 `eval_ops_scoped_env`。
**不能**安全合并：

- 合并 prelude+image ⇒ 丢掉 image-start 的 GDN 快照。删除旧图时只能
  重新 replay prelude；每轮一删，净收益≈0。
- 合并 image+tail ⇒ 丢掉 image-end 的页边界快照；下一轮前缀会退回
  图起点，整张图重算，灾难。

所以小 chunk 的下一刀不是块拼装，而是：
1. t≤64 的 prefill graph（重开已关闭的 prefill-graph 线，目标 −100ms）；
2. 或 GDN 前向支持 mid-chunk checkpoint（image-start/end），改动更大。

当前 native 6 轮（tokenize prefix + peer VLM + 并行重采样）：

```text
turn2 1259 / turn3 1293 / turn4 1336 / turn5 1358 / turn6 1359ms
handler 74–108ms；cache 98.7%+
```

> **下一阶段交接**：`packages/owl/roadmap.local/2026-11-26-带图TTFT-收尾与prefill-graph-交接.md`
> （t≤64 text-only prefill graph；native 1280×704 硬约束；不要降分辨率）。


---

## 9. t≤64 prefill graph（2026-11-26 判死，未保留代码/配置）

实测：70k native 下 tail t24 的图回放 host 仅 ~0.5ms，但
`prefill.harv.wall` p99 ≈123ms；小 chunk 是 GPU 计算（27B dense +
小 M GEMM/GDN），不是 host 固定税。6 轮 TTFT 只快 10–30ms，达不到
40–60ms，低于宿主抖动。

结论：t≤64 prefill graph 判死，代码/配置已移除；不要再以“图能省小
chunk”为前提排计划。下一刀改看 tail 小 M GEMM、图像块 325ms、VLM
墙钟与精确 prompt_end 快照。

---

## 10. tiny-T prefill attention split-K + 合并 prelude（2026-11-26 深夜）

### 10.1 nsys 定谳

70k append 的 3 个 chunk（prelude64 / image896 / tail24）每 rank：

```text
int8 prefill attention    413–420ms
  image 896 : 16 × 15.0ms = 240ms   gridX=14
  prelude64 : 16 × 5.6ms =  89ms   gridX=1
  tail24    : 16 × 5.4ms =  86ms   gridX=1
Marlin W4A8               169–171ms
TP allreduce              122–128ms
```

小 chunk 只有 `grid=1×Hq`（TP2 时 12 CTA），70k KV 由单 CTA 串行扫，
SM 利用率约 14% ⇒ **5.5ms/层与 T 几乎无关**。

### 10.2 split-K 核

新增 `crates/kernels/cu/attn/int8_prefill_split.cu`：

- 按 key block 切 `nparts=8`；每片独立 online softmax；
- 输出 f32 partial `[nparts,T,Hq,D+2]`（末尾 m/l）；
- `owl_int8_prefill_reduce` 归并 8 片 → f16 `[T,Hq,D]`；
- 只接 INT8 + `T≤64`；图像块/大块仍走原核；
- scratch 为 `PrefillSplitScratch`（8×64×Hq×258 f32，每卡约 6 MiB，
  `StatePool` 一次分配，逐层串行复用）。

nsys 复测：

```text
prelude64+tail24：32 次 × 5.5ms = 176ms
split-K          ：32 次 × 1.0ms =  32ms  + reduce 0.2ms
省 ~144ms/rank
```

### 10.3 合并 prelude + image

split-K 单独不降 TTFT：小 chunk 仍是 host 发射 ~137ms 主导。  
去掉 **image-start hard snap**（`prefill_step_chunk_msg` 的 `evict_snaps`）后，
append 从 3 块（64/896/24）变为 2 块（960/24），prelude 并入图像块。

实测 6 轮 native 1280×704：

```text
原基线        1259 / 1292 / 1359 / 1326 / 1356
split+merge   1127 / 1163 / 1212 / 1225 / 1201
```

10 轮滑窗：cache 98.7%+，无崩；连续删图正常。
4 轮 greedy 对拍（含图像、同 prompt）：split+merge 与 no-split 输出逐字相同。
6 轮 greedy 的 turn6 出现 `yellow/olive` 近 tie 翻转——split-K 改变了归约顺序，
不是事实错误；若要求逐 token 完全一致，需关闭 split-K / 只做 nparts=1。

### 10.4 删除路径

`evict_snaps` 不再生成 image-start 硬切点；`img_spans` / 删除识别 / leave-gap
保持。删除时回退到前一页边界快照，代价 <1 chunk；10 轮连续删图验证通过。
`img_evict::evict_snap_points` 纯函数保留（测试/未来锚点），生产不再调用。

### 10.5 当前基线

```text
client TTFT ~1.11–1.23s（70k、native、每轮 +1 图）
cache 98.7%+
server handler 80–110ms
VLM ~148ms
image chunk 960: attention 243ms + host；tail 24 split ~32ms
```

## 11. 整块 split-KV + 预处理/VLM host 收口（2026-11-27 子夜）

目标：把 70k 带图 append 从 1.11–1.23s 压到 1.0s 附近。

### 11.1 最终实测（native 1280×704，每轮 +1 新图）

同机、同会话、新截图颜色（每次请求都真正跑视觉塔）：

```text
turn 1..6 TTFT   1019 / 1030 / 980 / 1049 / 999 / 1018 ms
engine prefill   980 / 932 / 932 / 977 / 939 / 947 ms
handler           17 / 86 / 36 / 47 / 48 / 58 ms
cache            98.6–98.7%
```

对比上一轮同路径 1.11–1.23s，约省 120–220ms；多数轮已 ≤1.01s，
但仍有宿主抖动导致的 1.03–1.05s 离群。冷启动仍 ~34–36s（非本轮目标）。

### 11.2 split-KV 从 tiny-T 扩到整块

- `Int8PrefillSplit` 改为 **Br=128 / 8 warp**，grid =
  `ceil(T/128) × Hq × nparts`；`nparts=8`。
- scratch `PrefillSplitScratch` 上限 **max_t=1024**，
  `8×1024×Hq×258×f32` ≈ **96.8MiB/rank**（启动日志 `prefill.split`）。
- `prefill_chunk` 对 **T≤1024** 全部注入 scratch；T>1024 仍走原核。
- 效果（nsys，T=960 图像块）：`owl_int8_prefill_paged_split` 单层
  **11.3ms**（原核基线 15.5ms），整块 8 层 ≈181ms；tail T=24 单层
  **0.97ms**。
- 先试过“只把原核 Br 改 128、不做 split-K”：96 CTAs / 1 CTA per SM，
  append 反而 ~1.14s，已回退。**大 q tile 必须配 KV 分片补并行度**。

### 11.3 图像预处理：55ms → 5–16ms

`crates/models/src/vlm/preprocess.rs`：

- `resize_pil` 横/纵两趟按输出行并行；权重表提到趟外，内层改裸 `raw`
  索引（去 `get_pixel` 边界检查）。逐像素仍是 f64 累加 + 每趟 u8 round。
- `patchify` 按 2×2 merge 块并行写连续输出段，块内顺序不变。
- `bird_pixel_fingerprint` 复跑通过（逐位不变）。
- 另把 `VlmImage.pixel_values` 改成 `Pixels(Arc<Vec<f32>>)`：
  历史图 clone 从 ~11ms/张降到引用计数；4 图 handler 少 ~33ms。
  内容指纹 `Pixels::content_hash()` 用 `OnceLock` 缓存，删除识别/塔缓存
  查键不再每轮重扫 86MiB 像素（该缓存对 TTFT 是中性，保留作正确性收口）。

### 11.4 VLM host 39ms → 13–14ms

`MropeCfg::cos_sin` 按行并行（同一 f32 角度、同一 libm，逐位不变）。
`mrope` 10 项测试全过。视觉塔本体仍 ~60ms/新图，是当前最大单块之一。

### 11.5 保留/回退

保留：

- `running.rs` 的 `evict_snaps = Vec::new()`（合并 prelude+image）；
- page 边界快照 + leave-gap；
- 上一轮 image_evict / trim / DFlash 延迟 / tokenize 前缀 / VLM peer /
  preprocess 权重缓存，均未回退。

未保留：

- t≤64 prefill graph（此前已判死）；
- “原核 Br=128、无 split”（实测更慢）；
- ncu 附加（`malloc(): unaligned tcache chunk`，本机注入不兼容，未用）。

### 11.6 风险

1. 整块 split-KV 与 tiny-T split 归约顺序不同；6 轮 greedy 输出与
   `splitimg` 完全一致（blue/brown/green/purple/teal/olive），但仍不是
   逐 token 数学等价。严格等价需 nparts=1/原核。
2. scratch +96.8MiB/rank；20G 档当前余量够，但需纳入显存账。
3. Br=128 下 tail T=24 的 8 个 warp 大部分空转；当前端到端仍略优于
   Br64，若将来 tail 占比上升，应拆 Br64/Br128 双入口。
4. 预处理 rayon 与引擎收尾竞争会让 `images=pre` 在 5–16ms 间跳；
   不是正确性问题。
5. 本节时仍未稳定 <1s；**§12 RoPE 修复后稳态已 0.935–0.991s**。
   剩余大头：视觉塔 ~52–58ms、TP AR ~128ms、Marlin ~84ms、
   图像 attention ~181ms、handler 36–86ms。

### 11.7 最终二进制复测

重建后同池复测（6 轮，视觉塔每轮新图）：

```text
turn 1..6 TTFT   31423 / 1199 / 993 / 998 / 995 / 997 ms
engine prefill   31314 / 954 / 941 / 931 / 934 / 935 ms
```

稳态 4/6 轮已 ≤1s；turn2 是宿主/admission 离群（prefill 954ms 正常，
client 1199ms）。视觉塔 55–60ms、handler 30–55ms 仍在关键路径。

## 12. RoPE 核冗余修复（2026-11-27 上午，双 3080）

### 12.1 定谳

nsys 拆视觉塔（device 4，3520 patch / 13 层）：

```text
owl_rope_half_partial_f16   28 次 × 0.975ms = 27.3ms
flash_fwd_kernel            13 次 × 1.544ms = 20.1ms
Marlin/GEMM 三族                            ~28ms
塔总 busy 83.9ms / wall 85.3ms（GPU-bound，非 host）
```

RoPE 占塔 1/3，异常。源码：

```cuda
for (h = 0; h < heads; ++h)
  for (i = 0; i < half; ++i) {          // ← 每个线程都跑完整循环
     ... od[i] = ...; od[i+half] = ...;
  }
```

`blockDim.x = 128`，但 128 个线程执行**完全相同**的 `heads×half` 串行
循环并写同一地址；只有 partial 维直通用了 `threadIdx.x`。视觉塔
`heads=16, half=48` ⇒ 每线程 768 对、实际只需 768/128 = 6 对/线程。

### 12.2 修法

`crates/kernels/cu/elems/rope_f32.cu`（f16/f32 正向 + 两支 derope）：

```cuda
for (idx = threadIdx.x; idx < heads * half; idx += blockDim.x) {
    h = idx / half;
    i = idx % half;
    ... 同一浮点公式 ...
}
for (h = 0; h < heads; ++h)
    for (d = 2*half + threadIdx.x; d < head_dim; d += blockDim.x)
        od[d] = xs[d];
```

每对 `(head, i)` 只算一次；写值逐位不变，只去掉 128 份重复。

### 12.3 实测

```text
RoPE f16      0.975ms/次 → 0.030ms/次（~32×）
```

6 轮 native 新图（每轮视觉塔真跑）：

```text
turn 1..6 TTFT   35871 / 991 / 942 / 935 / 952 / 949 ms
engine prefill   35760 / 892 / 894 / 879 / 879 / 890 ms
视觉塔             58 / 59 / 79 / 52 / 51 / 56 ms
```

**稳态 append 全部 ≤1s（0.935–0.991s）**；对比 §11.7 的
0.993–0.998s，再省 ~40–50ms（文字主干里的 RoPE 也同享）。

### 12.4 验证

```bash
OWL_TEST_DEVICE=0000:01:00.0 cargo test -p owl-kernels --release \
  --features device --test derope_roundtrip rope -- --nocapture
# 4/4 通过：f32 worst 1.19e-7 / f16 9.77e-4
```

6 轮颜色答案正确：pink / green / purple / yellow / blue / green。

### 12.5 启动注意

3090 对 8140 现役占用时，`parallel.device = ["3080","3080"]` 可能把
占用者误报成候选持有者；本轮用显式 UUID 钉卡：

```bash
--set 'parallel.device=["GPU-7d9e88d8-6564-18a8-824b-81b78ffd463c","GPU-1f7690ca-5502-747e-9f66-6c30d6a8e385"]'
```

不要 pkill 8140 的 `./target/release/server`。

## 13. VLM host 表与视觉塔重叠（2026-11-27 上午，双 3080）

### 13.1 改动

`prepare_vlm_rank` 原顺序：

```text
inputs_with_positions (host 14ms) → tower (GPU 52–60ms) → combine
```

host 表（m-RoPE cos/sin、idx、pos）只依赖 ids/grids/positions，与塔权重
无关。改为 `tokio::task::spawn_blocking` 在塔前启动，塔跑完后再 await：

```rust
let host_handle = spawn_blocking(move || {
    let t = Instant::now();
    let r = vlm_host.inputs_with_positions(&ids, &grids, &[], F16, &positions);
    (r, t.elapsed())
});
... tower loop ...
let (ins, host_elapsed) = host_handle.await??;
```

错误仍向上传播；debug 的 `vlm-dbg` 日志移到 await 之后（内容不变）。
`broodcast_vlm_from_peer` 不动。

### 13.2 实测

同池、6 轮、每轮新图：

```text
before host overlap   TTFT 35871 / 991 / 942 / 935 / 952 / 949
                      prefill 35760 / 892 / 894 / 879 / 879 / 890
after  host overlap   TTFT 35867 / 949 / 936 / 927 / 935 / 954
                      prefill 35763 / 856 / 878 / 871 / 875 / 885
vlm-cost total        69–95ms → 52–60ms（host 被塔覆盖）
```

稳态仍全部 <1s，最好一轮 927ms。

### 13.3 `tp_ar=v1` A/B（失败，保持 ar2）

想试 v1 替代 ar2 的小包 barrier-only；`parallel.tp_ar=v1` + f8 下
短图请求卡在 scheduler 空转，300s 未返回（GPU 占用正常、无崩溃）。
已 kill 并回 ar2。**3080 TP2 保持 `tp_ar="ar2"` + `tp_ar_f8=true`。**

### 13.4 下一刀

当前剩余：视觉塔 flash ~20ms + GEMM ~28ms、TP AR ~128ms、
图像 attention ~181ms、Marlin ~84ms、server handler ~30–50ms。
视觉塔已无 host 空窗；再往下需要动 flash/GEMM 或 AR 结构。

## 14. AR barrier 的 PCIe x8 瓶颈（2026-11-27）

### 14.1 实证

nsys 同一 prefill：

```text
device3  owl_comm_ar_barrier_f16  128 次 × 1.015ms = 129.9ms
device4  owl_comm_ar_barrier_f16  128 次 × 0.060ms =   7.7ms
```

不是协议 bug：一端每次都在等另一端 ~1ms。对照 `nvidia-smi`：

```text
GPU0 01:00  RTX 3080  PCIe 3.0 x8   (20G)
GPU4 C1:00  RTX 3080  PCIe 3.0 x16  (20G)
```

x8 卡的 P2P/主机侧带宽是 x16 的一半，128 次 barrier 合计把 ~120ms
塞进 prefill。之前 top-down 只看到 “AR 128ms”，没有区分“传输/等待”。

### 14.2 设备顺序 A/B

| 顺序 | 6 轮 append TTFT |
|---|---|
| GPU0(x8) rank0 / GPU4(x16) rank1 | 949 / 936 / 927 / 935 / 954 |
| GPU4(x16) rank0 / GPU0(x8) rank1 | 1050 / 920 / 944 / 931 / 938 |

差异在宿主抖动内；**保持 GPU0 在前**（peer/视觉塔落在 x16 GPU4，
塔与广播更快）。若把两张 3080 都插到 x16 槽，预计可再省 ~100ms；
这是硬件动作，不是代码旋钮。

### 14.3 软件侧结论

- 不能靠 `tp_ar=v1`：实测短请求卡死 300s，已回退 ar2。
- 不能靠 `tp_ar_f8=false`：f16 fused AR 更慢（此前 1.16s）。
- 要再显著降 AR，只剩“减少跨卡次数”（层融合/流水并行）或换 x16 槽。
- 当前保留 `ar2 + f8`，peer=rank1=GPU4(x16)。

## 15. 内容指纹 clone 共享（2026-11-27，handler 快路）

### 15.1 定谳

给 `submit_session_checked` 加临时计时后（70k，4 图）：

```text
tok=1–3ms  law=9/18/28/37ms  pos=0.3ms  store=0.1µs
```

`law` 随图片数线性增长，来自 `image_pad_law` 的 `new_tags`：
`VlmImageKey::of` 要对每张图的 21MB 像素做 FNV。

`Pixels` 之前是：

```rust
pub struct Pixels {
    values: Arc<Vec<f32>>,
    hash: OnceLock<(u64,u64)>,   // ← clone 按值复制
}
```

`VlmImage` 从服务面缓存 clone 出来时，`OnceLock` 也被复制；上一轮
在**克隆体**上算出的 hash 不会回写服务面缓存的原件 ⇒ 每轮每张历史图
都重新扫 21MB。

### 15.2 修法

`hash` 改为 `Arc<OnceLock<...>>`，clone 共享同一格：

```rust
pub struct Pixels {
    values: Arc<Vec<f32>>,
    hash: Arc<OnceLock<(u64,u64)>>,
}
```

首次在任意克隆上算完，服务面缓存的原件/后续 clone 全部命中。

### 15.3 实测

```text
law  before  9.3 / 18.6 / 27.9 / 37.3 / 37.1 / 36.8 ms（1→4 图）
law  after   9.6 /  9.5 /  9.5 /  9.6 /  9.4 /  8.9 ms（恒定，只剩新图）
submit total 73 / 21 / 30 / 39 / 42 / 42 ms
             → 73 / 12 / 12 / 12 / 14 / 13 ms
```

6 轮 native（新图）：

```text
turn 1..6 TTFT   34367 / 1100 / 909 / 902 / 904 / 1114 ms
engine prefill   34242 /  871 / 871 / 873 / 872 / 1072 ms
```

正常轮 **902–909ms**；turn2/6 是 prefill 自身的宿主/分配离群
（871→1072ms），与 handler 无关。正常轮较 §13 的 927–954ms
再省 ~20–45ms。

### 15.4 剩余

- 新图内容指纹本身仍 ~9ms（21MB FNV），要再降需换并行/非像素哈希，
  会改 block tag，暂不动。
- `law` 其余部分 <1ms；handler 正常轮已 ~30ms 总。

## 16. 图像 attention split nparts 微基准（2026-11-27）

独立测试 `crates/kernels/tests/int8_prefill_probe.rs::split_bench_nparts`：

```text
T=960 L=70304 Hq=12 Hkv=2 (单层，3 发平均)

nparts=4   split 12.689ms  reduce 0.096ms  total 12.785ms
nparts=8   split 12.465ms  reduce 0.151ms  total 12.616ms
nparts=16  split 12.098ms  reduce 0.287ms  total 12.385ms
```

nparts 16 只快 ~0.23ms/层（8 层 ~1.8ms），但 partial scratch 从
96.8MiB 翻到 193.6MiB，reduce 也翻倍。**保持 nparts=8**，不值得为
<2ms 付双倍显存。

该测试保留，后续调 Br/Bc/softmax 可先跑它，避免每次起引擎。

### 16.1 当前正常轮

```text
TTFT 902–909ms；prefill 871–873ms；submit 12–14ms
```

剩余大头仍是图像 attention（单层 ~12ms × 8 层）、Marlin、
视觉塔；nparts 这条路已排除。

## 17. 10 轮图片滑窗手工验收（2026-11-27）

脚本：`/tmp/evict10.py`（10 张 1280×704 新图，窗口保留最近 3 张；
老 block 只去掉 image part，保留工具文本与问答）。

真实链路：

```text
system + 70k 随机词历史
每轮：user[text + image] → user[问颜色] → assistant[答案]
窗口：blocks[:-3].image = None（image_evict 自动打标）
```

结果（client TTFT / prompt / cached）：

```text
turn  1  35980ms  prompt 70264  cached     0  (冷)
turn  2    952ms  prompt 71224  cached 70240  98.6%
turn  3    909ms  prompt 72184  cached 71200  98.6%
turn  4    899ms  prompt 73144  cached 72160  98.7%
turn  5    906ms  prompt 73208  cached 72224  98.7%  ← 首次删图
turn  6    916ms  prompt 73272  cached 72288  98.7%
turn  7    907ms  prompt 73336  cached 72352  98.7%
turn  8    961ms  prompt 73400  cached 72416  98.7%
turn  9    915ms  prompt 73464  cached 72480  98.7%
turn 10    903ms  prompt 73528  cached 72544  98.7%
```

> 最终清洁分支复测走 **8235**：8135 上同时有真实 agent 流量
> （一次 152k prompt / tools=21 请求），会污染测试并排队 ~98s。
> 8235 是独占端口，以下数字为干净结果。

**9 轮 append 全部 <1s（0.892–0.962s）**；颜色答案
blue/brown/green/purple/teal/olive/purple/orange/green/magenta 正确。

删除路径日志（turn5–10 每轮）：

```text
删除识别: images=4(marked=4) ⇒ 删 896 tok / 28 页
leave-gap: 保留前缀 2167–2177 + 后缀 90 页 / 72224–72544 tok
           · 不改 K · 待释放旧链 118 块 · 宿主回灌 0 页
           · 快照重挂 3 条
```

即滑窗删除走的是 leave-gap 吸收，不是整链重算；KV 不改写、宿主零回灌，
cache 全程 98.6–98.7%。无 ERROR/panic，进程全程存活。

### 17.1 验收结论

- 多轮追加 + 每轮新图 + 图片滑窗删除：通过。
- TTFT：正常 append 0.89–0.96s。
- 删除后缓存不塌、快照重挂正常、无宿主回灌。
- 冷启动仍 ~35.7s（非本线目标）。

## 18. 25 轮图片滑窗验收（2026-11-27）

清洁分支、8235 独占口、fresh pool；70k 历史，每轮新图，窗口 3。

```text
turn 1   35947ms  cold
turn 2..25 TTFT（ms）：
962, 892, 905, 899, 899, 907, 979, 897, 908, 897, 904, 899,
1030, 893, 891, 894, 894, 894, 949, 912, 892, 892, 892, 891

n=24（append） min=891  median=898  mean=911.3  max=1030
<1s: 23/24（turn14=1030 为唯一离群）
cache: 98.61–98.67%
```

颜色答案 25/25 正确：
blue/brown/green/purple/teal/yellow/purple/orange/green/purple/
blue/orange/green/pink/cyan/yellow/blue/red/green/purple/green/
orange/blue/brown/green。

删除路径：

```text
删除识别 21 次（turn5..25）
每次删 896 tok / 28 页
leave-gap: 宿主回灌 0 页 / 快照重挂 3 条（21/21）
盘层重挂丢票: 0
ERROR / panic: 0
```

结论：25 轮滑窗后 cache 不衰减，删除始终走 leave-gap 吸收，
TTFT 中位数 898ms，除一次 1.03s 离群外全部 <1s。
