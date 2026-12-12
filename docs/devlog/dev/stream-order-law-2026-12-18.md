# 跨流依赖律：从"又一次竞态"到契约面收口（2026-12-18）

> 本文是**律文的施工记录**。律文本身（对外契约、给下一个人看的）在
> `crates/backends/iface/src/contract.rs::UpStream` 的头注 + §三.9a（`AGENTS.md`）
> —— 本文只讲为什么这么收口、以及收口的边界在哪。

## 1. 病历（同一类病，第 N 次）

| 时间 | 现场 | 症状 | 当时的处置 |
|---|---|---|---|
| 2026-10-16 | `alloc{zero}` 的 memset 在 COMPUTE、搬运在 H2D | 晚到的 memset 把刚落地的搬运抹成 0 | `note_zeroing` / `wait_zeroing` 每块事件账 |
| 2026-12-16 | `UploadAndLaunch` 复合口 | 上传与发射不同流 ⇒ 会读半块 | 复合命令强制"同流"（上传固定落 COMPUTE）+ 路由不在 COMPUTE 就拒 |
| **2026-12-18** | `formats/load.rs` 的 i8 行量化派生 | **词表尾部（含 `<|im_end|>`）被量化成 0**（`q=0, s=1.0`）⇒ 某些 boot 里模型永远停不下来（写满 max_tokens） | 本次：**契约面收口**（律 + 栅栏 + server 自动补序/响亮拒 + 门） |

三次都是**同一个物理事实**：`UpStream::H2d` 的 `.await` 只保证**已入队**，流间零隐式依赖。
前两次各自加了一个"针对那一条路径"的补丁 —— 所以还会有第三次。

本次病根的细节值得记住：**记账时机错**。第一版修法把
`note_h2d_write` 放在 `memcpy_htod_async` **之前** —— 事件只覆盖"记录当刻之前已入队"
的工作，于是消费者等到的等待**不含这次搬运**，序等于没建。
门（`stream_order_gate`）当场抓住（拷贝内容 ≠ 上传内容），记账挪到入队之后才绿。
⇒ **"加事件"不等于"加对事件"**：事件的语义边界是"记录当刻"，这条也写进了律。

## 2. 收口的三层（缺一层都还会复发）

### 层 1：契约（`owl-iface`）

- `UpStream` 的文档从"一句提醒"升级成**律**：两条合法形态 + 一条禁令 + 病历；
- 新增 `DeviceClient::fence_streams(from)`：语义 = `from` 记事件、其余流 `waitEvent`
  ⇒ **设备端排队、零 host 阻塞**（`sync` 是全设备排干，装载期贵且没必要）；
- `upload_pinned_on` / `upload_pinned` 的文档改成"提交即回执，**只保证已入队**"，
  并把消费侧义务直接指到 `fence_streams`。

默认实现退化为 `sync()`（CPU/测试面语义等价）⇒ 后端只实现能付得起的那一档。

### 层 2：后端自动序 + 响亮拒（`owl-cuda`）

- **唯一咽喉**：`GpuCtx::block_ptr(id, stream)` —— launch 入参解析、copy/memset/
  write/dtoh 全经由它取指针。在这里查"H2d 未观察写账"（`h2d_ev`），命中就
  `stream_wait_event`（零 host 阻塞）⇒ **忘了 fence 也不会错**；
- **记账面**：`Htod` / `UploadPinned` / `HtodChunks` / `HtodChunk` / `HtodRaw` 落
  `H2d` 时登记事件（**必须在 DMA 入队之后**）；`Sync` / `fence_streams(H2d)` / `Free` /
  同块再写 ⇒ 清账或替换；
- **捕获期拒**：图内不能有 `cuStreamWaitEvent` ⇒ 捕获窗里引用"H2d 未观察写块"、
  或做 H2d 写，一律**响亮拒**（不静默分叉）；
- **零成本**：`h2d_ev` 空（稳态）时只是一次 `is_empty()`；只有装载期才有查表成本。

### 层 3：门（`crates/backends/cuda/tests/stream_order_gate.rs`）

三条断言，把"机制真的生效"变成可判定事实，而不是"这次恰好没坏"：

1. `H2d` 上传 → COMPUTE 消费 ⇒ 自动补序次数 **+1**，且拷贝内容**逐字节等于**上传内容；
2. `Compute` 上传 → COMPUTE 消费 ⇒ 补序次数 **不变**（同流不许白付事件）；
3. 显式 `fence_streams(H2d)` ⇒ 账清空，后续消费**不再**补序。

运行：`OWL_TEST_DEVICE=... cargo test -p owl-cuda --test stream_order_gate`（未设 = skip）。

## 3. 收口的边界（诚实清单）

- **覆盖**：凡经 `block_ptr` 的块消费面（launch/copy/memset/htod/write/dtoh）都在内；
- **不在内**：①arena **段**（`Arg::Segment`）——段身份经账房解析，尚未接入本账；
  ②`Swap`（换页腿，走自己的 P2P 事件面）；③跨 rank（TP）面 —— 各自有自己的序契约；
- **不替代**调用方判断：`H2d` 与 COMPUTE 的**真实并行**仍然值得用（装载面与计算重叠），
  律只说"消费前必须有序"，没说"必须同流"。

## 4. 为什么这类病以前抓不住

坏状态**在同一 boot 内 100% 稳定**（权重是一次性加载的），只在 **boot 之间**翻面。
于是所有"同 build 内 A/B 一致"的判据都看不见它，而它表现成"首请求 hash 变 / EOS 抽签 /
数值彩票"，每次都能指向不同的可疑面。

⇒ 本次之后多了一条**独立判据**：**同一个 build 的两个 boot 必须逐位一致**
（本仓以前没有这条；投机档的 `[head-row]` 探针 + `phase=verify` 逐行 logits 就是为它加的，
留在分支 `feat/qwen4-cpu-share`，不进主干）。
