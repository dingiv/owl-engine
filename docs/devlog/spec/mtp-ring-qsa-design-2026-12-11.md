# mtp_ring × Qwen4-QSA：为什么没直接接（2026-12-11 评估）

> 背景：`[spec] mtp_ring = true` 把草稿链的物理存储压成固定环
> （`capacity = align_up(max(min_ctx, sink + window + depth + page), page)`）。
> 27B MTP 档已经用它把草稿池从"满 ctx"降到 384 页。Qwen4 上用不了 ——
> boot 直接拒：
>
> ```
> [boot] 引擎装配失败: QSA(mtp): 草稿 KV 页数 384 ≠ 主池页数 8192（压缩行与 KV 行不同尺）
> ```

## 1. 收益到底有多大（先量，再决定）

| ctx | 草稿池（bf16） | 草稿池（fp8） | 环档（估算） |
|---:|---:|---:|---:|
| 16,384 | 32 MiB | 16 MiB | ~4 MiB |
| 262,144 | **512 MiB** | **256 MiB** | **~24 MiB** |

（`草稿池 = nb 槽 × mtp_block_bytes`；262144 档 `nb = 8192`，每槽 64 KiB(bf16)/32 KiB(fp8)。）

⇒ 环在 262144 档能省 **~490 MiB（bf16）/ ~230 MiB（fp8）**，占整卡 1.5% / 0.7%。
而且实测：235k 会话几乎把 8192 槽用满（7360 槽），所以"预分配浪费"只有 ~30 MiB ——
环省下的是**"草稿能看全上下文"这件事本身**。

## 2. 为什么不能只放宽那个 boot 检查

Qwen4 草稿层的 QSA 索引器有两套地址：

| 面 | 寻址 | 环下的后果 |
|---|---|---|
| 草稿 KV 行 | `slot = bt[logical_page] * page + off`（bt 由**环映射**给出） | ✅ 天然支持（逻辑页 → 环页，回卷即覆盖） |
| 索引器**压缩组键** | `slot = phys_page * states + (cpos % states)`，`cpos = pos / compress`，**`pos` 是绝对位置** | ❌ 环是**别名**映射：位置 p 与 p-capacity 落在同一物理页 ⇒ 旧组键被新组覆盖 |
| 读视图 | `visible_groups[t] = min((pos+1)/compress, seq_len/compress)` | ❌ 环只留窗口，但 `visible` 报的是绝对组数 ⇒ 索引器会去扫已被覆盖的组 |

`build_metadata`（`crates/models/src/layers/qwen4_qsa/paged.rs`）把 `logical_pos` 与
`visible` 从**同一个 pos** 导出，所以"位置保持绝对、可见组数窗口化"这件事它表达不了。

而 `qsa_indexer.cu` 两个核（短档 + `paged_big` 流式档）都是：

```cuda
const int vis = min(visible[t], G_max);
for (int g = warp; g < vis; g += nwarp) { ... scores[g] = dot(q, key(g)); ... }
```

`g` 同时是 `scores[]` 的下标**和**组号（top-k 的排序/名次也按它算）⇒ 想只扫"最后
`min(vis, window_groups)` 组"，得引入 `vis_lo` 并把每处 `g` 换成 `vis_lo + g`（含
`s_sel`/`s_tmp` 的槽位与名次）。

**这个核同时服务 target 的 QSA 注意力**（不是草稿专用）⇒ 改它等于改主路径，
一旦索引出错是输出级 corruption，不是草稿变差。风险/收益比：~230 MiB vs 主路径。

## 3. 如果要做，工作清单（按依赖序）

1. `paged.rs::build_metadata`：新增"窗口帧"输出 —— `visible` 走压缩长度、`logical_pos`
   保持绝对（新增 `vis_lo[t]` = `max(0, total_groups - window_groups)`），保持旧路径
   逐字节不变（`vis_lo == 0` 时所有表达式退化成现状）；
2. `QsaStepTables` + `ops/attn.rs` + driver：加一条 `vis_lo` 输入（默认全 0 的常量张量）；
3. `qsa_indexer.cu` 两个核：`g` → `vis_lo + g`（scores 下标、`group_row(g)`、top-k 名次、
   `gb_eff` 裁边都要跟着改），并加"`vis_lo == 0` 时 SASS 与现版一致"的 A/B；
4. `draft/qwen4_mtp/{forward,graph}.rs`：读视图一拆二 —— 写槽用**环表**（绝对 pos），
   注意力/QSA 用**窗口视图**（sink 页 + 最近 window 页，`visible` 压缩）；
5. `mem/state.rs`：`mtp_pages == nb_kv` 的硬断放宽成 `mtp_pages == ring.capacity_pages()`
   且 `capacity_pages ≤ nb_kv`；
6. 验收：AL（应与线性档 ±0.1）、16k/64k/235k 三点 decode、以及 `mtp_ring=false` 的
   逐位回归（同一 prompt 输出 sha256 相同）。

## 4. 现状与替代

- **内容寻址复用**（`mtp_chain_reuse`，已落地）解决了"链页需求 = 2× 上下文"的
  **池容量**问题：235k 追问在 8192 页池上直接跑，不再需要 `max_context_length=524288`。
- **`[store.kv] draft_kv_dtype = "fp8"`**（已实测可跑）：草稿池 512 → **256 MiB**，
  代价 = AL 2.83/2.86 → **2.68/2.61（−5~9%）**，per-token 持平（14.14/2.68 ≈ 14.08/2.86）。
  即"要显存就 fp8，要 AL 就 bf16"，缺省保持 bf16。
- 环（`mtp_ring`）留给"已经吃满 32 GB、且愿意押主路径内核"的场景；在那之前
  `mtp_ring` 对 Qwen4 保持 boot 拒绝（响亮，不静默退化）。
