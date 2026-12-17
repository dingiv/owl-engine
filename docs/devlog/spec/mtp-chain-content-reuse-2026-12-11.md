# MTP 草稿链的内容寻址复用（2026-12-11）

> 问题：`Runtime.max_context_length = 262144`（池 8192 页）下，235k 的追问**直接被拒**：
>
> ```
> [WARN] turn 起点:草稿链预留失败 … 需 7361 块,空闲 4070
> [WARN] 启动失败（只弃本 turn）：容量不足：草稿链需 7361 页（cover 235544 tok / 页 32）
> ```
>
> 绕法是 `--set runtime.max_context_length=524288`（池翻倍到 16384 页 = 5.44 GiB）。
> 本文是根修：**链页按内容身份跨会话复用**，不再"每个新会话重建整条链"。

## 1. 为什么可以复用

草稿链每行是 `(h_{p-1}, x_p)` 的 K/V，`h` = target 的 hidden —— **token 前缀的纯函数**
（同 token 前缀 ⇒ 同 hidden ⇒ 同链行）。target 的前缀缓存早就按"页尾 `ChainHash`"
做内容寻址了；草稿链用的是**同一套页宽（32 tok）与同一套内容身份**，所以可以照抄。

顺带一个结构性便宜：草稿层的 QSA `compressed`（组键）按**物理页**寻址
（`compressed[phys_page, states, 1, idx_dim]`），所以**共享物理页 = 同时共享组键**，
不需要额外拷贝。

代码里原本的注释自己写着「保留前缀的 mtp 条目虽语义可复用……重建面 = 0 起步」——
那时还没有 prefill extend（链是从 0 开始写的），这条一直没做。

## 2. 设计

### 2.1 缓存条目（一条）

```rust
struct MtpChainEntry { hashes: Vec<ChainHash>, pages: Vec<u32> }
```

- **只留一条**：草稿链页池只有一份满 ctx 的量（`mtp_pages = nb`），留多条直接吃干。
- **连带存整条 hash 链**（不是只存最后一个边界）：追问命中的前缀长度是**填窗请求的
  页数**，而条目登记时链已经随生成往后长过几页 —— 只存最后一个边界会永远差几页而失配。
  存下 hash 链就能按 `hashes[m-1]` 对齐任意 `m ≤ 条目长度`。

### 2.2 所有权 = 转移，不是加引用

条目登记时对每页 `incref` 一次（缓存自己持有一份）。被领走时**转移**这份引用给新会话
（不再 `incref`）；被替换/丢弃时归还。于是"写链的会话 + 缓存"共享同一批物理页，
**页数不翻倍**——这正是复用要解决的问题。

### 2.3 三个入口

| 入口 | 时机 | 动作 |
|---|---|---|
| `ensure_mtp_for_len` | 链增长（prefill 每 chunk / decode 每轮） | 把"已 hash 的页边界"登记进条目（hash 链长度当指纹，长度不变就不重建） |
| `commit_session_prefix`（前缀命中） | 新会话落到复用面 | ① 同会话续写：旧表够长 ⇒ 留前 `m` 页（`incref` 后整体还旧表）；② 跨会话：从条目**领走**前 `m` 页 |
| `mtp_release_idle` | 链池不够（准入预保留失败前的第一刀） | 按 `last_use` LRU 放掉**空闲会话**的链（纯派生资产；target 链/会话身份不动） |

失败一律**退回重建**（空表 ⇒ extend 写满整条链），不影响正确性。

### 2.4 引擎侧：借来的前缀不能清压缩行

`exec/draft/qwen4_mtp/forward.rs` 的 extend 原来在 `fresh_chain` 时把
`carry / carry_len / compressed` 整片清零。压缩行是**按物理页**寻址的、属于捐赠者——
清掉等于把借来的组键抹了（草稿索引器会瞎选组）。

新增会话事实 `AgentSession.mtp_inherited_pages`（`commit_session_prefix` 写入）：
- `fresh_chain`（空表）：三件全清（旧行为）；
- `inherited > 0`：**只清 carry**（per-session 的跨 chunk raw K 尾；页 32 / 组 4 ⇒
  复用边界天然组对齐，从 0 起步是对的）；
- 同会话续写（表非空、inherit=0）：不清（旧行为）。

### 2.5 开关

`[spec] mtp_chain_reuse`（缺省 `true`）。`false` = 退回"每会话重建整条链"（A/B 与回退面）。
`profiles/full.toml` 已补该键。

## 3. 实测（4080 / GGUF / MTP d3 + lookup / 同协议 followup）

| 口径 | 修前 | 修后 |
|---|---|---|
| 235k 追问 @ `max_context_length=262144`（池 8192） | **拒**（需 2×7360 页） | **110~137 t/s**，借 7358 页 |
| 32k / 64k / 131k / 235k 连跑（一个 boot） | 235k 点失败 | **153.9 / 111.6 / 133.3 / 110.4** |
| 追问 TTFT（32k/64k/131k/235k） | — | 453 / 463 / 507 / 503 ms |
| 增量 prefill | — | 2440 / 2391 / 2180 / 2223 t/s |
| 前缀命中 | 235456/235468 ✓ | 同 ✓ |
| AL（draft 平均接受长度） | 2.47~2.48 | **2.47**（借来的链与重建的链等价） |
| std @262144 五点 decode | 200.8/198.9/216.5/193.6/173.2 | 同 |
| std @16384 五点 decode | 228/179/217/195/196 | 同（无回撤） |

引擎日志（一个 boot 四个点）：

```
草稿链前缀复用:session=2 借到 1024 页（extend 面从 1024 页起）
草稿链前缀复用:session=3 借到 2048 页
草稿链前缀复用:session=4 借到 4096 页
草稿链腾位：放掉空闲会话的链 3192 页（需求 4132，现空闲 4096）
草稿链腾位：放掉空闲会话的链 4139 页（需求 7361，现空闲 4063）
草稿链前缀复用:session=5 借到 7358 页
```

## 4. 测试

- `owl-store`：新增 `session::bank_tests::mtp_chain_prefix_reuse_by_content`
  （登记 / 同 key 领走同一批物理页 / `m < 条目长度` 按第 m 页身份对齐 / 异 key 丢弃并还引用）
  与 `mtp_release_idle_frees_only_idle_chains`（只放空闲、忙会话一根不动）。
  全量 `owl-store` **308 passed**。
- `owl-engine`：`mtp` 22 / `draft::` 5 / `spec::` 20 全绿。

## 5. 没做的（明确边界）

1. **冷的长 turn 仍需要一条完整链**（target 池与链池是两个账域）：235k 冷 prefill 要 7361 页，
   池 8192 刚够；先跑过别的会话时靠 §2.3 的"放空闲链"腾出来。
2. **`mtp_ring`（物理环）对 Qwen4 的 QSA 没接线**：boot 直接拒
   `QSA(mtp): 草稿 KV 页数 384 ≠ 主池页数 8192（压缩行与 KV 行不同尺）`。
   接上它才是"冷的长 turn 也 O(window)"的正解 —— 需要让 QSA 的压缩行索引跟着环走。
3. 链页复用的**输入面**只认 target 的内容身份（`ChainHash`）。跨模型/跨权重不共享
   （页池本来就是 per-boot 的，越界即 boot 崩，天然隔离）。

## 6. 后续（2026-12-11 同日）：`draft_kv_dtype = fp8` 的实测

既然环要走主路径内核（见 `mtp-ring-qsa-design-2026-12-11.md`），先把"不动代码"的那半做了：

| 档 | 草稿池 @262144 | AL（16k / 262k） | per-token |
|---|---:|---|---|
| bf16（缺省） | 512 MiB | 2.86 / 2.83 | 4.92 / 5.25 ms |
| **fp8（`[store.kv] draft_kv_dtype`）** | **256 MiB** | **2.61 / 2.68** | **5.12 / 5.28 ms** |

⇒ 省 256 MiB，代价 AL −5~9%、per-token 持平。缺省保持 bf16（要 AL）；显存紧时切 fp8。
数据：`docs/bench/qwen4-35b/data-2026-12-11-owl/std-gguf-mtp3-ctx{16k,262k}-draftkvfp8.json`。
